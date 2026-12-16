import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))
data.pop('size', None)
# size was removed: it carried non-positive (corrupted) integer values, so no valid upsampling factors were recoverable; default size=(2, 2) applies
tensorflow.keras.layers.UpSampling2D(**data)