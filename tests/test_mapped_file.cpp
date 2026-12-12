#include "MappedFile.hpp"

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

// Compile-time checks on RAII / move-only / explicit operator bool semantics
static_assert(!std::is_copy_constructible_v<MappedFile>, "MappedFile must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<MappedFile>, "MappedFile must not be copy-assignable");
static_assert(std::is_nothrow_move_constructible_v<MappedFile>, "MappedFile must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<MappedFile>, "MappedFile must be nothrow move-assignable");
static_assert(!std::is_convertible_v<MappedFile, bool>, "operator bool() must be explicit");

void write_bytes(const std::string& path, const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary);
    assert(out.is_open());
    if (!values.empty()) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
    }
}

void test_open_and_read() {
    const std::string path = "build/test_mapped_tmp.bin";
    const std::vector<float> expected = {1.5f, -2.25f, 42.0f, 0.0f, 3.14159f};
    write_bytes(path, expected);

    {
        MappedFile file = MappedFile::open(path);
        assert(static_cast<bool>(file));
        if (!file) {
            assert(false);
        }
        assert(file.size() == expected.size() * sizeof(float));
        assert(file.data() != nullptr);

        std::vector<float> actual(expected.size());
        std::memcpy(actual.data(), file.data(), file.size());
        assert(actual == expected);
    }

    std::remove(path.c_str());
}

void test_empty_file() {
    const std::string path = "build/test_mapped_empty.bin";
    write_bytes(path, {});

    {
        MappedFile file = MappedFile::open(path);
        assert(!file);
        assert(file.size() == 0);
        assert(file.data() == nullptr);
    }

    std::remove(path.c_str());
}

void test_nonexistent_file() {
    bool threw = false;
    try {
        auto file = MappedFile::open("build/does_not_exist_12345.bin");
        (void)file;
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

void test_move_semantics() {
    const std::string path_a = "build/test_mapped_move_a.bin";
    const std::string path_b = "build/test_mapped_move_b.bin";
    const std::vector<float> data_a = {1.0f, 2.0f, 3.0f};
    const std::vector<float> data_b = {9.0f, 8.0f, 7.0f, 6.0f};
    write_bytes(path_a, data_a);
    write_bytes(path_b, data_b);

    {
        // Move constructor
        MappedFile a = MappedFile::open(path_a);
        const std::byte* orig_ptr = a.data();
        const size_t orig_size = a.size();

        MappedFile moved(std::move(a));
        assert(!a);
        assert(a.data() == nullptr);
        assert(a.size() == 0);

        assert(static_cast<bool>(moved));
        assert(moved.data() == orig_ptr);
        assert(moved.size() == orig_size);

        // Move assignment (replaces an existing valid mapping)
        MappedFile b = MappedFile::open(path_b);
        const std::byte* b_ptr = b.data();
        const size_t b_size = b.size();

        moved = std::move(b);
        assert(!b);
        assert(b.data() == nullptr);
        assert(b.size() == 0);

        assert(static_cast<bool>(moved));
        assert(moved.data() == b_ptr);
        assert(moved.size() == b_size);

        std::vector<float> read_back(data_b.size());
        std::memcpy(read_back.data(), moved.data(), moved.size());
        assert(read_back == data_b);
    }

    std::remove(path_a.c_str());
    std::remove(path_b.c_str());
}

}  // namespace

int main() {
    test_open_and_read();
    test_empty_file();
    test_nonexistent_file();
    test_move_semantics();
    std::cout << "All MappedFile tests passed!" << std::endl;
    return 0;
}
