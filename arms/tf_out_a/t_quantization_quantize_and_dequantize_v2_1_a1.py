import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow (using installed TF 2.x)
# Task 2: Generate input data
# Task 3: Call the API tf.quantization.quantize_and_dequantize_v2
# tf.quantization.quantize_and_dequantize_v2(input, input_min, input_max,
#     signed_input=True, num_bits=8, range_given=False,
#     round_mode='HALF_TO_EVEN', name=None, narrow_range=False, axis=None)

input_arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32)
input_min = tf.constant(1.0, tf.float32)
input_max = tf.constant(6.0, tf.float32)

input_quant = tf.quantization.quantize_and_dequantize_v2(
    input_arr,
    input_min,
    input_max,
    num_bits=8,
    signed_input=True,
    range_given=True,
    round_mode='HALF_TO_EVEN'
)

print(input_quant)