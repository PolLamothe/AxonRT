#include "MappedFile.hpp"

#include <fcntl.h>     // ::open, O_RDONLY
#include <sys/mman.h>  // ::mmap, ::munmap, PROT_READ, MAP_PRIVATE, MAP_FAILED
#include <sys/stat.h>  // ::fstat, struct stat
#include <unistd.h>    // ::close
#include <stdexcept>

MappedFile MappedFile::open(const std::string& path){
    int fd = ::open(path.c_str(), O_RDONLY);
    if(fd == -1){
        throw std::runtime_error("Couldn't open "+path+" file");
    }
    struct stat st{};
    if(::fstat(fd, &st) == -1){
        ::close(fd);
        throw std::runtime_error("Error while fetching file stat");
    }

    if(st.st_size == 0){
        ::close(fd);
        return MappedFile(nullptr,0);
    }
    
    void* ptr = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if(ptr == MAP_FAILED){
        ::close(fd);
        throw std::runtime_error("Fail to mmap the file");
    }
    ::close(fd);
    
    return MappedFile(ptr, static_cast<size_t>(st.st_size));
}

MappedFile::~MappedFile(){
    if(data_ != nullptr){
        ::munmap(data_,size_);
    }
}

MappedFile::MappedFile(MappedFile&& other) noexcept {
    data_ = other.data_;
    other.data_ = nullptr;
    size_ = other.size_;
    other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if(this == &other){
        return *this;
    }
    if (data_ != nullptr) ::munmap(data_, size_);
    data_ = other.data_;
    other.data_ = nullptr;
    size_ = other.size_;
    other.size_ = 0;
    return *this;
}

const std::byte* MappedFile::data() const noexcept{
    return static_cast<const std::byte*>(data_);
}

size_t MappedFile::size() const noexcept{
    return size_;
}

MappedFile::operator bool() const noexcept{
    return data_ != nullptr;
}