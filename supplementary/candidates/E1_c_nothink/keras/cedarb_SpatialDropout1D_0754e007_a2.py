import pickle
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0754e0070bc3448c914813a010a5fcd3d1edca82.p', 'rb'))
# 'rate' removed: it was an array causing an ambiguous truth value; layer now uses the default dropout rate (0.0), which does not affect tensor layout.
tensorflow.keras.layers.SpatialDropout1D(**{k: v for k, v in data.items() if k != 'rate'})