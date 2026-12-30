CXX      := g++
CXXFLAGS := -O3 -std=c++17 -fopenmp -Wall -Wextra -march=native
TARGET   := surface_code
SHOTS    ?= 20000

.PHONY: all build run plot clean

all: build

build: $(TARGET)

$(TARGET): surface_code.cpp
	$(CXX) $(CXXFLAGS) surface_code.cpp -o $(TARGET)

run: $(TARGET)
	./$(TARGET) --shots $(SHOTS) --out threshold_results.json

plot: threshold_results.json plot_threshold.py
	python3 plot_threshold.py

clean:
	rm -f $(TARGET) *.o
