#pragma once

#include "json.hpp"
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace agnes {

struct StTensorInfo {
    std::string shard_path;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t file_offset = 0; // absolute byte offset inside shard file
    uint64_t nbytes = 0;
};

class SafetensorsIndex {
public:
    std::unordered_map<std::string, StTensorInfo> tensors;

    bool load(const std::string& model_dir, std::string* err = nullptr) {
        std::string idx_path = model_dir + "/model.safetensors.index.json";
        std::string idx_json;
        if (!read_entire_file(idx_path, idx_json)) {
            if (err) *err = "failed to open " + idx_path;
            return false;
        }
        JsonValue root;
        if (!json_parse(idx_json, root, err)) return false;
        const auto& wm = root.at("weight_map");
        if (!wm.is_obj()) {
            if (err) *err = "missing weight_map";
            return false;
        }

        // Cache unique shard headers
        std::unordered_map<std::string, bool> loaded_shards;
        for (const auto& kv : wm.obj_val) {
            std::string shard_file = kv.second.get_str();
            if (loaded_shards.count(shard_file)) continue;
            loaded_shards[shard_file] = true;
            std::string full_path = model_dir + "/" + shard_file;
            if (!parse_shard_header(full_path, err)) return false;
        }
        return true;
    }

    bool read_tensor_bytes(const std::string& name, std::vector<uint8_t>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& info = it->second;
        out.resize(info.nbytes);
        return pread_all(info.shard_path, info.file_offset, out.data(), info.nbytes);
    }

    static bool pread_all(const std::string& path, uint64_t offset, void* dst, uint64_t nbytes) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        bool ok = pread_fd(fd, offset, dst, nbytes);
        ::close(fd);
        return ok;
    }

    static bool pread_fd(int fd, uint64_t offset, void* dst, uint64_t nbytes) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        uint64_t done = 0;
        while (done < nbytes) {
            size_t chunk = static_cast<size_t>(std::min<uint64_t>(nbytes - done, 64ULL << 20));
            ssize_t r = ::pread(fd, p + done, chunk, static_cast<off_t>(offset + done));
            if (r <= 0) return false;
            done += static_cast<uint64_t>(r);
        }
        return true;
    }

    static bool read_entire_file(const std::string& path, std::string& out) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (sz < 0) { std::fclose(f); return false; }
        out.resize(static_cast<size_t>(sz));
        size_t rd = std::fread(out.data(), 1, static_cast<size_t>(sz), f);
        std::fclose(f);
        return rd == static_cast<size_t>(sz);
    }

private:
    bool parse_shard_header(const std::string& path, std::string* err) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "failed to open shard " + path;
            return false;
        }
        uint64_t hdr_len = 0;
        if (!pread_fd(fd, 0, &hdr_len, 8) || hdr_len > (256ULL << 20)) {
            ::close(fd);
            if (err) *err = "bad safetensors header length in " + path;
            return false;
        }
        std::string hdr_str(hdr_len, '\0');
        if (!pread_fd(fd, 8, hdr_str.data(), hdr_len)) {
            ::close(fd);
            if (err) *err = "failed reading header in " + path;
            return false;
        }
        ::close(fd);

        JsonValue hdr;
        if (!json_parse(hdr_str, hdr, err)) return false;
        uint64_t data_base = 8 + hdr_len;
        for (const auto& kv : hdr.obj_val) {
            if (kv.first == "__metadata__") continue;
            const auto& v = kv.second;
            StTensorInfo info;
            info.shard_path = path;
            info.dtype = v.at("dtype").get_str();
            for (const auto& d : v.at("shape").arr_val) info.shape.push_back(d.get_int());
            const auto& offs = v.at("data_offsets");
            uint64_t o0 = static_cast<uint64_t>(offs[0].get_int());
            uint64_t o1 = static_cast<uint64_t>(offs[1].get_int());
            info.file_offset = data_base + o0;
            info.nbytes = o1 - o0;
            tensors[kv.first] = std::move(info);
        }
        return true;
    }
};

} // namespace agnes
