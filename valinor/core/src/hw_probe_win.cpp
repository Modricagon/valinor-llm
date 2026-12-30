#include "valinor/core/hw_probe.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/core/health_guard.hpp"

#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace valinor::core {

namespace {

constexpr uint64_t kBytesPerMib = 1024ULL * 1024ULL;
constexpr uint64_t kMinDiscreteVramMib = 7168;

// Standard DXGI interface IIDs expressed as pure ISO C++20 GUIDs (avoids MSVC __uuidof extension).
constexpr GUID kIidDxgiFactory1 = {
    0x770aae78u, 0xf26fu, 0x4dbau, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}
};
constexpr GUID kIidDxgiAdapter3 = {
    0x645967a4u, 0x1392u, 0x4310u, {0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}
};

// Move-only RAII wrapper for Win32 HMODULE.
class ScopedHModule {
public:
    explicit ScopedHModule(HMODULE h = nullptr) noexcept : handle_(h) {}
    ~ScopedHModule() {
        if (handle_) {
            FreeLibrary(handle_);
        }
    }
    ScopedHModule(const ScopedHModule&) = delete;
    ScopedHModule& operator=(const ScopedHModule&) = delete;
    ScopedHModule(ScopedHModule&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    ScopedHModule& operator=(ScopedHModule&& other) noexcept {
        if (this != &other) {
            if (handle_) FreeLibrary(handle_);
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] HMODULE get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

private:
    HMODULE handle_ = nullptr;
};

// Move-only RAII wrapper for COM interfaces.
template <typename T>
class ScopedComPtr {
public:
    ScopedComPtr() noexcept = default;
    explicit ScopedComPtr(T* ptr) noexcept : ptr_(ptr) {}
    ~ScopedComPtr() { reset(); }

    ScopedComPtr(const ScopedComPtr&) = delete;
    ScopedComPtr& operator=(const ScopedComPtr&) = delete;
    ScopedComPtr(ScopedComPtr&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    ScopedComPtr& operator=(ScopedComPtr&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    void reset(T* ptr = nullptr) noexcept {
        if (ptr_) {
            ptr_->Release();
        }
        ptr_ = ptr;
    }

    [[nodiscard]] T** put() noexcept {
        reset();
        return &ptr_;
    }

    [[nodiscard]] T* get() const noexcept { return ptr_; }
    [[nodiscard]] T* detach() noexcept { return std::exchange(ptr_, nullptr); }
    [[nodiscard]] T* operator->() const noexcept { return ptr_; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
};

using KmtCloseFn = NTSTATUS (APIENTRY *)(const D3DKMT_CLOSEADAPTER*);

// Move-only RAII wrapper for D3DKMT adapter handles.
class ScopedKmtAdapter {
public:
    ScopedKmtAdapter(D3DKMT_HANDLE h, KmtCloseFn close_fn) noexcept
        : handle_(h), close_fn_(close_fn) {}
    ~ScopedKmtAdapter() {
        if (handle_ != 0 && close_fn_ != nullptr) {
            D3DKMT_CLOSEADAPTER ca = { handle_ };
            close_fn_(&ca);
        }
    }
    ScopedKmtAdapter(const ScopedKmtAdapter&) = delete;
    ScopedKmtAdapter& operator=(const ScopedKmtAdapter&) = delete;

    [[nodiscard]] D3DKMT_HANDLE get() const noexcept { return handle_; }

private:
    D3DKMT_HANDLE handle_   = 0;
    KmtCloseFn    close_fn_ = nullptr;
};

} // namespace

Result<HardwareSnapshot> probe_os_hardware(const IEnvProvider& env) {
    // Serialize DXGI/D3DKMT enumeration across threads (e.g. concurrent /api/snapshot & startup)
    static auto* probe_mu = new std::mutex();
    std::lock_guard<std::mutex> probe_lk(*probe_mu);

    HardwareSnapshot hw;
    hw.probed     = true;
    hw.is_windows = true;
    hw.cpu_cores  = std::max<uint32_t>(1u, std::thread::hardware_concurrency());

    // 1. Host RAM via GlobalMemoryStatusEx, clamping physical available by commit headroom.
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        hw.ram_total_mib = static_cast<uint64_t>(ms.ullTotalPhys / kBytesPerMib);
        uint64_t avail_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
        if (ms.ullAvailPageFile > 0) {
            avail_bytes = std::min<uint64_t>(avail_bytes, static_cast<uint64_t>(ms.ullAvailPageFile));
        }
        hw.ram_avail_mib = avail_bytes / kBytesPerMib;
    }

    // 2. Pre-HIP AMD GPU enumeration via DXGI + D3DKMT local VRAM segment statistics.
    std::vector<GpuDeviceInfo> all_gpus;
    ScopedHModule h_dxgi(LoadLibraryA("dxgi.dll"));
    ScopedHModule h_gdi(LoadLibraryA("gdi32.dll"));

    if (h_dxgi) {
        using CreateDxgiFn = HRESULT (WINAPI *)(REFIID, void**);
        using KmtOpenFn    = NTSTATUS (APIENTRY *)(D3DKMT_OPENADAPTERFROMLUID*);
        using KmtQInfoFn   = NTSTATUS (APIENTRY *)(const D3DKMT_QUERYADAPTERINFO*);
        using KmtQStatsFn  = NTSTATUS (APIENTRY *)(const D3DKMT_QUERYSTATISTICS*);

        auto p_create = reinterpret_cast<CreateDxgiFn>(GetProcAddress(h_dxgi.get(), "CreateDXGIFactory1"));
        auto p_open   = h_gdi ? reinterpret_cast<KmtOpenFn>(GetProcAddress(h_gdi.get(), "D3DKMTOpenAdapterFromLuid")) : nullptr;
        auto p_close  = h_gdi ? reinterpret_cast<KmtCloseFn>(GetProcAddress(h_gdi.get(), "D3DKMTCloseAdapter")) : nullptr;
        auto p_qinfo  = h_gdi ? reinterpret_cast<KmtQInfoFn>(GetProcAddress(h_gdi.get(), "D3DKMTQueryAdapterInfo")) : nullptr;
        auto p_qstats = h_gdi ? reinterpret_cast<KmtQStatsFn>(GetProcAddress(h_gdi.get(), "D3DKMTQueryStatistics")) : nullptr;

        ScopedComPtr<IDXGIFactory1> fac;
        if (p_create && SUCCEEDED(p_create(kIidDxgiFactory1, reinterpret_cast<void**>(fac.put()))) && fac) {
            std::set<std::pair<LONG, DWORD>> seen_luid;
            std::set<std::tuple<UINT, UINT, UINT>> seen_bdf;
            for (UINT i = 0;; ++i) {
                ScopedComPtr<IDXGIAdapter1> ad;
                if (fac->EnumAdapters1(i, ad.put()) == DXGI_ERROR_NOT_FOUND) {
                    break;
                }
                if (!ad) {
                    continue;
                }

                DXGI_ADAPTER_DESC1 desc{};
                if (FAILED(ad->GetDesc1(&desc))) {
                    continue;
                }
                if (desc.VendorId != 0x1002 || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                    continue;
                }
                if (!seen_luid.insert({desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart}).second) {
                    continue;
                }

                bool has_render_or_compute = true;
                bool is_sw                 = false;
                bool is_hybrid_integrated  = false;
                bool has_bdf               = false;
                UINT bus = 0, dev = 0, fn = 0;

                if (p_open && p_close && p_qinfo) {
                    D3DKMT_OPENADAPTERFROMLUID oa{};
                    oa.AdapterLuid = desc.AdapterLuid;
                    if (p_open(&oa) == 0) {
                        ScopedKmtAdapter kmt_guard(oa.hAdapter, p_close);

                        D3DKMT_ADAPTERTYPE atype{};
                        D3DKMT_QUERYADAPTERINFO qt{};
                        qt.hAdapter              = kmt_guard.get();
                        qt.Type                  = KMTQAITYPE_ADAPTERTYPE;
                        qt.pPrivateDriverData    = &atype;
                        qt.PrivateDriverDataSize = sizeof(atype);
                        if (p_qinfo(&qt) == 0) {
                            has_render_or_compute = (atype.RenderSupported != 0 || atype.ComputeOnly != 0);
                            is_sw                 = (atype.SoftwareDevice != 0);
                            is_hybrid_integrated  = (atype.HybridIntegrated != 0);
                        }

                        D3DKMT_ADAPTERADDRESS addr{};
                        D3DKMT_QUERYADAPTERINFO qa{};
                        qa.hAdapter              = kmt_guard.get();
                        qa.Type                  = KMTQAITYPE_ADAPTERADDRESS;
                        qa.pPrivateDriverData    = &addr;
                        qa.PrivateDriverDataSize = sizeof(addr);
                        if (p_qinfo(&qa) == 0 && addr.BusNumber != 0xFFFFFFFFu) {
                            has_bdf = true;
                            bus     = addr.BusNumber;
                            dev     = addr.DeviceNumber;
                            fn      = addr.FunctionNumber;
                        }
                    }
                }

                if (!has_render_or_compute || is_sw) {
                    continue;
                }
                if (has_bdf && !seen_bdf.insert(std::make_tuple(bus, dev, fn)).second) {
                    continue;
                }

                std::string desc_str;
                for (size_t c = 0; c < 128 && desc.Description[c] != L'\0'; ++c) {
                    const wchar_t wc = desc.Description[c];
                    desc_str.push_back((wc >= 32 && wc < 127) ? static_cast<char>(wc) : ' ');
                }

                uint64_t total_bytes = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                uint64_t used_bytes  = 0;
                bool got_kmt_vram    = false;

                if (p_qstats) {
                    D3DKMT_QUERYSTATISTICS q{};
                    q.Type        = D3DKMT_QUERYSTATISTICS_ADAPTER;
                    q.AdapterLuid = desc.AdapterLuid;
                    if (p_qstats(&q) == 0) {
                        uint64_t seg_limit    = 0;
                        uint64_t seg_resident = 0;
                        const ULONG nseg = q.QueryResult.AdapterInformation.NbSegments;
                        for (ULONG s = 0; s < nseg; ++s) {
                            D3DKMT_QUERYSTATISTICS qs{};
                            qs.Type                   = D3DKMT_QUERYSTATISTICS_SEGMENT;
                            qs.AdapterLuid            = desc.AdapterLuid;
                            qs.QuerySegment.SegmentId = s;
                            if (p_qstats(&qs) == 0 && !qs.QueryResult.SegmentInformation.Aperture) {
                                seg_limit    += static_cast<uint64_t>(qs.QueryResult.SegmentInformation.CommitLimit);
                                seg_resident += static_cast<uint64_t>(qs.QueryResult.SegmentInformation.BytesResident);
                            }
                        }
                        if (seg_limit > 0) {
                            total_bytes  = seg_limit;
                            used_bytes   = seg_resident;
                            got_kmt_vram = true;
                        }
                    }
                }

                uint64_t wddm_budget_bytes = 0;
                {
                    ScopedComPtr<IDXGIAdapter3> ad3;
                    if (SUCCEEDED(ad->QueryInterface(kIidDxgiAdapter3,
                                                     reinterpret_cast<void**>(ad3.put()))) && ad3) {
                        DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
                        if (SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi)) &&
                            vmi.Budget > 0) {
                            wddm_budget_bytes = vmi.Budget;
                            if (!got_kmt_vram && total_bytes > vmi.Budget) {
                                used_bytes = total_bytes - vmi.Budget + vmi.CurrentUsage;
                            }
                        }
                    }
                }

                GpuDeviceInfo g;
                g.device_index       = static_cast<int>(all_gpus.size());
                g.drm_render_minor   = -1;
                g.pci_vendor_id      = desc.VendorId;
                g.pci_device_id      = desc.DeviceId;
                g.name               = desc_str;
                if (has_bdf) {
                    char bdf[32];
                    std::snprintf(bdf, sizeof(bdf), "0000:%02x:%02x.%u", bus, dev, fn);
                    g.pci_bus_id = bdf;
                }
                g.gfx_target_version = classify_amd_pci_device(desc.DeviceId, desc_str);
                g.arch               = classify_gfx_version(g.gfx_target_version);
                g.vram_total_mib     = total_bytes / kBytesPerMib;
                g.vram_used_mib      = used_bytes / kBytesPerMib;
                g.vram_free_mib      = g.vram_total_mib > g.vram_used_mib ? (g.vram_total_mib - g.vram_used_mib) : 0;
                g.vram_budget_mib    = wddm_budget_bytes / kBytesPerMib;
                g.render_accessible  = true;
                g.is_unified         = is_unified_gfx_version(g.gfx_target_version);
                g.is_discrete        = !g.is_unified && !is_hybrid_integrated &&
                                       g.vram_total_mib >= kMinDiscreteVramMib;
                g.is_free            = is_gpu_free_for_plan(g);

                all_gpus.push_back(std::move(g));
            }
        }
    }

    hw.gpus = apply_visible_devices_filter(all_gpus, env, hw.hip_visible_explicit);
    return hw;
}

namespace {

struct CachedDxgiHealth {
    std::mutex                  mu;
    bool                        dll_loaded = false;
    HMODULE                     h_dxgi     = nullptr;
    IDXGIFactory1*              fac        = nullptr;
    std::vector<IDXGIAdapter3*> adapters;

    void release_dxgi() noexcept {
        for (IDXGIAdapter3* ad3 : adapters) {
            if (ad3 != nullptr) {
                ad3->Release();
            }
        }
        adapters.clear();
        if (fac != nullptr) {
            fac->Release();
            fac = nullptr;
        }
    }
};

CachedDxgiHealth& cached_dxgi_health() noexcept {
    // Process-lifetime cache avoids repeated LoadLibraryA/FreeLibrary("dxgi.dll") +
    // CreateDXGIFactory1 stalls (~15-22 ms per 500 ms health poll) and exit-time COM unload hazards.
    static auto* cache = new CachedDxgiHealth();
    return *cache;
}

void enumerate_dxgi_health_adapters(CachedDxgiHealth& cache) noexcept {
    cache.release_dxgi();
    if (!cache.dll_loaded) {
        cache.dll_loaded = true;
        cache.h_dxgi     = LoadLibraryA("dxgi.dll");
    }
    if (!cache.h_dxgi) {
        return;
    }
    using CreateDxgiFn = HRESULT (WINAPI *)(REFIID, void**);
    auto p_create = reinterpret_cast<CreateDxgiFn>(
        GetProcAddress(cache.h_dxgi, "CreateDXGIFactory1"));
    if (!p_create ||
        FAILED(p_create(kIidDxgiFactory1, reinterpret_cast<void**>(&cache.fac))) ||
        cache.fac == nullptr) {
        cache.fac = nullptr;
        return;
    }

    std::set<std::pair<LONG, DWORD>> seen_luid;
    for (UINT i = 0;; ++i) {
        ScopedComPtr<IDXGIAdapter1> ad;
        if (cache.fac->EnumAdapters1(i, ad.put()) == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        DXGI_ADAPTER_DESC1 desc{};
        if (!ad || FAILED(ad->GetDesc1(&desc))) {
            continue;
        }
        if (desc.VendorId != 0x1002 || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
            desc.DedicatedVideoMemory < kMinDiscreteVramMib * kBytesPerMib) {
            continue;
        }
        // Deduplicate by AdapterLuid so duplicate DXGI entries never double-count or pick stale ordinals.
        if (!seen_luid.insert({desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart}).second) {
            continue;
        }
        ScopedComPtr<IDXGIAdapter3> ad3;
        if (SUCCEEDED(ad->QueryInterface(
                kIidDxgiAdapter3, reinterpret_cast<void**>(ad3.put()))) && ad3) {
            cache.adapters.push_back(ad3.detach());
        }
    }
}

std::pair<HealthReading, bool> query_cached_dxgi_health(const CachedDxgiHealth& cache) noexcept {
    HealthReading out{};
    bool had_error = false;
    for (IDXGIAdapter3* ad3 : cache.adapters) {
        DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
        HRESULT hr = ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi);
        if (FaultInjector::instance().has_active_faults() &&
            !FaultInjector::instance().check(kFaultDxgiQueryVmiFail).ok()) {
            hr = DXGI_ERROR_DEVICE_REMOVED;
        }
        if (hr != S_OK) {
            had_error = true;
            continue;
        }
        if (vmi.Budget > 0) {
            const double ratio =
                static_cast<double>(vmi.CurrentUsage) / static_cast<double>(vmi.Budget);
            if (!out.vram_available || ratio > out.vram_pressure_ratio) {
                out.vram_available      = true;
                out.vram_pressure_ratio = ratio;
                out.vram_used_mib       = static_cast<uint64_t>(vmi.CurrentUsage / kBytesPerMib);
                out.vram_budget_mib     = static_cast<uint64_t>(vmi.Budget / kBytesPerMib);
                out.vram_used_bytes     = static_cast<uint64_t>(vmi.CurrentUsage);
                out.vram_total_bytes    = static_cast<uint64_t>(vmi.Budget);
                out.is_wddm_budget      = true;
            }
        }
    }
    return {out, had_error};
}

} // namespace

Result<HealthReading> probe_os_health() {
    auto& cache = cached_dxgi_health();
    std::lock_guard<std::mutex> lk(cache.mu);

    // Check IDXGIFactory1::IsCurrent() on every poll to recover automatically from WDDM TDR / hotplug.
    const bool factory_stale =
        (cache.fac == nullptr) ||
        (cache.fac->IsCurrent() == FALSE) ||
        (FaultInjector::instance().has_active_faults() &&
         !FaultInjector::instance().check(kFaultDxgiFactoryStale).ok());

    bool refreshed = false;
    if (factory_stale) {
        enumerate_dxgi_health_adapters(cache);
        refreshed = true;
    }

    auto [out, had_error] = query_cached_dxgi_health(cache);
    if (had_error) {
        if (!refreshed) {
            // QueryVideoMemoryInfo returned a non-S_OK HRESULT (e.g. DXGI_ERROR_DEVICE_REMOVED /
            // DXGI_ERROR_INVALID_CALL): release cached COM handles, re-enumerate once, and retry.
            enumerate_dxgi_health_adapters(cache);
            auto [retry_out, retry_err] = query_cached_dxgi_health(cache);
            out = retry_out;
            if (retry_err) {
                cache.release_dxgi();
            }
        } else {
            cache.release_dxgi();
        }
    }

    return out;
}

} // namespace valinor::core
