import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/c397a1dfc5297fbd87b7d8b1c3ebff6fab67de22.p', 'rb'))
# time_major=True removed: outputs are now batch-major; downstream code expecting time-major layout must transpose.
tensorflow.keras.layers.Layer(**data)