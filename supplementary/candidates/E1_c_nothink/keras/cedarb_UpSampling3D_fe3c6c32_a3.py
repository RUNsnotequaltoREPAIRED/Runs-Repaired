import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/fe3c6c32f54e7dea637dfd12190ac5c10bd6fdae.p', 'rb'))
# 'data_format' layout semantics removed with invalid 'size'; downstream users relying on that channel-axis layout must re-specify it explicitly.
data.pop('size', None)
tensorflow.keras.layers.UpSampling3D(**data)