```python
import pickle
import inspect
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.TextVectorization/22b1f8486ece7d1d05f1698afee4976168eae194.p', 'rb'))


def _get_text_vectorization():
    # Newer Keras: TextVectorization lives directly under keras.layers
    if hasattr(tensorflow.keras.layers, 'TextVectorization'):
        return tensorflow.keras.layers.TextVectorization
    # Older TF: experimental path
    if hasattr(tensorflow.keras.layers, 'experimental') and hasattr(
        tensorflow.keras.layers.experimental, 'preprocessing'
    ):
        return tensorflow.keras.layers.experimental.preprocessing.TextVectorization
    raise AttributeError("TextVectorization layer not found in this