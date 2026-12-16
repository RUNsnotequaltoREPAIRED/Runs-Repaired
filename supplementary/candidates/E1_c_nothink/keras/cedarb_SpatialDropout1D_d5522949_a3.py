import pickle
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d55229497f960151a60279ac566181af4f89ea60.p', 'rb'))
# Note: array-valued 'rate' argument removed; layer now uses default rate, so dropout probability is 0.5 rather than the removed per-position values.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)