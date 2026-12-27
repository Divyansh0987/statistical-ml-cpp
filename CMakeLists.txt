cmake_minimum_required(VERSION 3.20)
project(statistical_ml_cpp)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_executable(app src/linear-regression.cpp)

target_link_libraries(app PRIVATE Eigen3::Eigen)