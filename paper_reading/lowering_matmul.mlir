// C is an input/output accumulation buffer. Zero it first for plain A*B.
module {
  func.func @matmul_accumulate(%a: memref<2x3xf32>, %b: memref<3x4xf32>,
                               %c: memref<2x4xf32>) {
    linalg.matmul ins(%a, %b : memref<2x3xf32>, memref<3x4xf32>)
                  outs(%c : memref<2x4xf32>)
    return
  }
}
