import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
print(tf.__version__)

# Task 2: Generate input data
x = np.array([1, 2, 3, np.inf, 5, 6, 7, np.nan, 9, 10], dtype=np.float64)

# Task 3: Call the API
# tf.experimental.numpy.isinf is incompatible with TF 2.19 + NumPy 2.x
# ('numpy.dtypes.Float64DType' object has no attribute 'is_floating'),
# so use the equivalent tf.math.is_inf on a tensor.
result = tf.math.is_inf(tf.convert_to_tensor(x))
print(result)