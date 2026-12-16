import pickle
import numpy as np
import tensorflow
# NOTE: 'causal' removed (unsupported by AdditiveAttention); attention is now non-causal, so queries may attend to future timesteps (no causal masking applied downstream).
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/5ff78b47d2e036bf16f62ad68b8d644f75f076a9.p', 'rb'))
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)