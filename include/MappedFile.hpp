#pragma once
#include <cstddef>
#include <string>

class MappedFile{
    private:
        void* data_ = nullptr;
        size_t size_ = 0;
        MappedFile(void* data, size_t size) noexcept : data_(data),size_(size){}
    public:
        static MappedFile open(const std::string& path);
        ~MappedFile();
        MappedFile(const MappedFile&) = delete;
        MappedFile& operator=(const MappedFile&) = delete;

        MappedFile(MappedFile&&) noexcept;
        MappedFile& operator=(MappedFile&&) noexcept;

        const std::byte* data() const noexcept;
        size_t size() const noexcept;
        explicit operator bool() const noexcept;
};