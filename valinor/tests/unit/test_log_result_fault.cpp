#include <doctest.h>

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/log.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

using namespace valinor::core;

namespace {

class MapEnvProvider final : public IEnvProvider {
public:
    std::unordered_map<std::string, std::string> vars;
    std::optional<std::string> get(std::string_view name) const override {
        auto it = vars.find(std::string(name));
        if (it == vars.end()) return std::nullopt;
        return it->second;
    }
};

} // namespace

TEST_CASE("Log levels, default stderr sink, sink override, and printf formatting") {
    CHECK(log_level_name(LogLevel::Trace) == "TRACE");
    CHECK(log_level_name(LogLevel::Debug) == "DEBUG");
    CHECK(log_level_name(LogLevel::Info) == "INFO");
    CHECK(log_level_name(LogLevel::Warn) == "WARN");
    CHECK(log_level_name(LogLevel::Error) == "ERROR");
    CHECK(log_level_name(LogLevel::Fatal) == "FATAL");
    CHECK(log_level_name(LogLevel::Off) == "OFF");
    CHECK(log_level_name(static_cast<LogLevel>(99)) == "UNKNOWN");

    const LogLevel prev = get_log_level();

    // Exercise default stderr sink briefly at Trace level
    set_log_sink({});
    set_log_level(LogLevel::Trace);
    log_message(LogLevel::Trace, "smoke", "stderr sink check");
    log_printf(LogLevel::Trace, "smoke", nullptr);

    struct Entry {
        LogLevel    level;
        std::string tag;
        std::string msg;
    };
    std::vector<Entry> entries;
    set_log_sink([&](LogLevel lvl, std::string_view tag, std::string_view msg) {
        entries.push_back({lvl, std::string(tag), std::string(msg)});
    });

    set_log_level(LogLevel::Warn);
    CHECK(get_log_level() == LogLevel::Warn);

    log_message(LogLevel::Info, "test", "filtered out");
    log_message(LogLevel::Warn, "test", "kept warning");
    log_printf(LogLevel::Error, "fmt", "code=%d msg=%s", 42, "boom");

    // Heap formatting path (> 512 bytes)
    std::string long_str(700, 'x');
    log_printf(LogLevel::Fatal, "long", "%s", long_str.c_str());

    set_log_level(LogLevel::Off);
    log_message(LogLevel::Fatal, "off", "silenced");
    log_printf(LogLevel::Fatal, "off", "silenced %d", 1);

    set_log_sink({});
    set_log_level(prev);

    REQUIRE(entries.size() == 3);
    CHECK(entries[0].level == LogLevel::Warn);
    CHECK(entries[0].msg == "kept warning");
    CHECK(entries[1].level == LogLevel::Error);
    CHECK(entries[1].msg == "code=42 msg=boom");
    CHECK(entries[2].level == LogLevel::Fatal);
    CHECK(entries[2].msg.size() == 700);
}

TEST_CASE("Status and Result<T> value/error ergonomics across all ErrorCodes") {
    CHECK(error_code_name(ErrorCode::Ok) == "Ok");
    CHECK(error_code_name(ErrorCode::InvalidArgument) == "InvalidArgument");
    CHECK(error_code_name(ErrorCode::NotFound) == "NotFound");
    CHECK(error_code_name(ErrorCode::IoError) == "IoError");
    CHECK(error_code_name(ErrorCode::CorruptFormat) == "CorruptFormat");
    CHECK(error_code_name(ErrorCode::UnsupportedFormat) == "UnsupportedFormat");
    CHECK(error_code_name(ErrorCode::UnsupportedHardware) == "UnsupportedHardware");
    CHECK(error_code_name(ErrorCode::OutOfMemory) == "OutOfMemory");
    CHECK(error_code_name(ErrorCode::Overflow) == "Overflow");
    CHECK(error_code_name(ErrorCode::PermissionDenied) == "PermissionDenied");
    CHECK(error_code_name(ErrorCode::StaleCache) == "StaleCache");
    CHECK(error_code_name(ErrorCode::InjectedFault) == "InjectedFault");
    CHECK(error_code_name(ErrorCode::InternalError) == "InternalError");
    CHECK(error_code_name(ErrorCode::Cancelled) == "Cancelled");
    CHECK(error_code_name(ErrorCode::ServiceUnavailable) == "ServiceUnavailable");
    CHECK(error_code_name(static_cast<ErrorCode>(999)) == "Unknown");

    Status canc = Status::Cancelled("aborted");
    CHECK_FALSE(canc.ok());
    CHECK(canc.code == ErrorCode::Cancelled);
    CHECK(canc.to_string() == "Cancelled: aborted");

    Status ok = Status::Ok();
    CHECK(ok.ok());
    CHECK(static_cast<bool>(ok));
    CHECK(ok.to_string() == "Ok");

    Status err = Status::Error(ErrorCode::OutOfMemory, "vram exhausted");
    CHECK_FALSE(err.ok());
    CHECK(err.code == ErrorCode::OutOfMemory);
    CHECK(err.to_string() == "OutOfMemory: vram exhausted");
    CHECK(Status::Error(ErrorCode::NotFound, "").to_string() == "NotFound");

    Result<int> r_ok(123);
    CHECK(r_ok.ok());
    CHECK(static_cast<bool>(r_ok));
    CHECK(r_ok.value() == 123);
    const Result<int>& cr_ok = r_ok;
    CHECK(cr_ok.value() == 123);
    CHECK(r_ok.error_code() == ErrorCode::Ok);
    CHECK(r_ok.status().ok());
    CHECK(r_ok.value_or(999) == 123);
    CHECK(Result<int>(456).value() == 456);

    Result<int> r_err(Status::Error(ErrorCode::NotFound, "missing"));
    CHECK_FALSE(r_err.ok());
    CHECK(r_err.error_code() == ErrorCode::NotFound);
    CHECK(r_err.status().message == "missing");
    CHECK(r_err.value_or(999) == 999);
}

TEST_CASE("FaultInjector once, after, always, Ok-upgrade, and ScopedFault RAII move-assign") {
    auto& fi = FaultInjector::instance();
    fi.clear_all();
    CHECK_FALSE(fi.has_active_faults());
    CHECK(fi.check(kFaultHipOom).ok());
    CHECK(fi.trigger_count("never_registered") == 0);

    // Passing Status::Ok() gets upgraded to ErrorCode::InjectedFault
    fi.inject_once("auto_err", Status::Ok());
    Status auto_s = fi.check("auto_err");
    CHECK_FALSE(auto_s.ok());
    CHECK(auto_s.code == ErrorCode::InjectedFault);
    CHECK(fi.check("unrelated_fault").ok());
    fi.clear("auto_err");

    fi.inject_once(kFaultHipOom, Status::Error(ErrorCode::OutOfMemory, "sim OOM"));
    CHECK(fi.has_active_faults());
    Status s1 = fi.check(kFaultHipOom);
    CHECK_FALSE(s1.ok());
    CHECK(s1.code == ErrorCode::OutOfMemory);
    CHECK(fi.trigger_count(kFaultHipOom) == 1);
    CHECK(fi.check(kFaultHipOom).ok());

    fi.inject_after(kFaultIoReadFail, 2, 2, Status::Error(ErrorCode::IoError, "sim IO"));
    CHECK(fi.check(kFaultIoReadFail).ok());
    CHECK(fi.check(kFaultIoReadFail).ok());
    CHECK_FALSE(fi.check(kFaultIoReadFail).ok());
    CHECK_FALSE(fi.check(kFaultIoReadFail).ok());
    CHECK(fi.check(kFaultIoReadFail).ok());
    CHECK(fi.trigger_count(kFaultIoReadFail) == 2);

    {
        ScopedFault g1(kFaultDiskFull, Status::Error(ErrorCode::IoError, "disk full"), /*always=*/true);
        ScopedFault g2(kFaultIoWriteFail, Status::Error(ErrorCode::IoError, "write fail"), /*always=*/false);
        g1 = std::move(g2); // Clears kFaultDiskFull, adopts kFaultIoWriteFail
        CHECK(fi.check(kFaultDiskFull).ok());
        CHECK_FALSE(fi.check(kFaultIoWriteFail).ok());
        CHECK(fi.check(kFaultIoWriteFail).ok()); // Once exhausted
    }
    CHECK(fi.check(kFaultIoWriteFail).ok());

    fi.clear_all();
    CHECK_FALSE(fi.has_active_faults());
}

TEST_CASE("Clock, EnvProvider, RealFileSystem, FNV-1a, and CRC-32") {
    RealClock clk;
    const int64_t t1 = clk.steady_ns();
    const int64_t t2 = clk.steady_ns();
    CHECK(t2 >= t1);
    CHECK(clk.system_epoch_ns() > 0);

    RealEnvProvider real_env;
    CHECK_FALSE(real_env.get("VALINOR_DEFINITELY_UNSET_ENV_VAR_9999").has_value());

    MapEnvProvider env;
    env.vars["FLAG_TRUE"]  = "ON";
    env.vars["FLAG_FALSE"] = "off";
    env.vars["FLAG_BAD"]   = "maybe";
    env.vars["NUM_OK"]     = "4096";
    env.vars["NUM_BAD"]    = "abc";
    env.vars["EMPTY"]      = "";

    CHECK(env.is_set("FLAG_TRUE"));
    CHECK_FALSE(env.is_set("MISSING"));
    CHECK_FALSE(env.is_set("EMPTY"));
    CHECK(env.get_bool("FLAG_TRUE", false) == true);
    CHECK(env.get_bool("FLAG_FALSE", true) == false);
    CHECK(env.get_bool("FLAG_BAD", true) == true);
    CHECK(env.get_bool("EMPTY", true) == true);
    CHECK(env.get_bool("MISSING", false) == false);
    CHECK(env.get_int("NUM_OK", 0) == 4096);
    CHECK(env.get_int("NUM_BAD", 77) == 77);
    CHECK(env.get_int("EMPTY", 55) == 55);
    CHECK(env.get_int("MISSING", 88) == 88);

    const auto tmp_dir  = std::filesystem::temp_directory_path() / "valinor_core_sys_test";
    const auto tmp_file = tmp_dir / "payload.bin";
    const auto missing  = tmp_dir / "does_not_exist.bin";
    RealFileSystem fs;
    CHECK(fs.create_directories({}).ok());
    REQUIRE(fs.create_directories(tmp_dir).ok());

    // Error paths on missing file
    CHECK_FALSE(fs.exists(missing));
    CHECK_FALSE(fs.is_regular_file(missing));
    CHECK_FALSE(fs.file_size(missing).ok());
    CHECK_FALSE(fs.mtime_ns(missing).ok());
    CHECK_FALSE(fs.read_all(missing).ok());
    CHECK_FALSE(fs.read_range(missing, 0, 4).ok());
    CHECK_FALSE(fs.remove_file(missing));
    CHECK_FALSE(fs.write_all(tmp_dir / "no_such_subdir" / "x.bin", {}).ok());

    const std::vector<uint8_t> data = {1, 2, 3, 4, 5, 6, 7, 8};
    REQUIRE(fs.write_all(tmp_file, data).ok());
    CHECK(fs.exists(tmp_file));
    CHECK(fs.is_regular_file(tmp_file));

    auto sz = fs.file_size(tmp_file);
    REQUIRE(sz.ok());
    CHECK(sz.value() == data.size());

    auto mt = fs.mtime_ns(tmp_file);
    REQUIRE(mt.ok());

    auto all = fs.read_all(tmp_file);
    REQUIRE(all.ok());
    CHECK(all.value() == data);

    auto range = fs.read_range(tmp_file, 2, 4);
    REQUIRE(range.ok());
    CHECK(range.value() == std::vector<uint8_t>({3, 4, 5, 6}));

    // Zero-length read_range & empty file write/read_all
    auto zero_range = fs.read_range(tmp_file, 0, 0);
    REQUIRE(zero_range.ok());
    CHECK(zero_range.value().empty());
    const auto empty_f = tmp_dir / "empty.bin";
    REQUIRE(fs.write_all(empty_f, {}).ok());
    auto empty_all = fs.read_all(empty_f);
    REQUIRE(empty_all.ok());
    CHECK(empty_all.value().empty());
    CHECK(fs.remove_file(empty_f));

    // Short read past EOF
    CHECK_FALSE(fs.read_range(tmp_file, 6, 10).ok());

    {
        ScopedFault f(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "read fault"), true);
        CHECK_FALSE(fs.read_all(tmp_file).ok());
        CHECK_FALSE(fs.read_range(tmp_file, 0, 2).ok());
        CHECK_FALSE(fs.file_size(tmp_file).ok());
        CHECK_FALSE(fs.mtime_ns(tmp_file).ok());
    }
    {
        ScopedFault f(kFaultDiskFull, Status::Error(ErrorCode::IoError, "disk full"), true);
        CHECK_FALSE(fs.write_all(tmp_file, data).ok());
        CHECK_FALSE(fs.create_directories(tmp_dir / "blocked").ok());
    }
    {
        ScopedFault f(kFaultIoWriteFail, Status::Error(ErrorCode::IoError, "write fault"), true);
        CHECK_FALSE(fs.write_all(tmp_file, data).ok());
    }

    CHECK(fs.remove_file(tmp_file));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    const std::string tv = "123456789";
    const uint32_t crc = crc32_ieee(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(tv.data()), tv.size()));
    CHECK(crc == 0xCBF43926u);
    CHECK(fnv1a_64("valinor") != fnv1a_64("VALINOR"));
}
