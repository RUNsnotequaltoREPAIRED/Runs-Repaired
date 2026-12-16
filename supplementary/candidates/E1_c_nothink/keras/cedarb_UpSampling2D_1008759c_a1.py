import pickle
import numpy
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/1008759c264ab75557634d6cc390f413aa36b08c.p', 'rb'))
# 'size' removed: invalid non-positive values; default size=(2, 2) means spatial dims are upsampled 2x (not the custom layout implied by the removed size)
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)