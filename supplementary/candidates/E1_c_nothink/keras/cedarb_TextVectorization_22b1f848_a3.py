import pickle
import types
import tensorflow
from tensorflow.keras.layers import TextVectorization
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.TextVectorization/22b1f8486ece7d1d05f1698afee4976168eae194.p', 'rb'))
if not hasattr(tensorflow.keras.layers, 'experimental'):
    tensorflow.keras.layers.experimental = types.SimpleNamespace(
        preprocessing=types.SimpleNamespace(TextVectorization=TextVectorization)
    )
tensorflow.keras.layers.experimental.preprocessing.TextVectorization(**data)