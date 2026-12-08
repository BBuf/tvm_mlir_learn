CXX ?= c++
CXXFLAGS ?= -O3 -Wall -std=c++11

unit_test: test_matrix_multiply.cpp MMult0.h MMult_4x4_8.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) test_matrix_multiply.cpp $(LDFLAGS) -o $@

.PHONY: clean
clean:
	$(RM) unit_test test_matrix_multiply.o
