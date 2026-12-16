import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/74d8c0808be09f18737eb2bab7bca570d071c87e.p', 'rb'))

if 'shape' in data and isinstance(data['shape'], list):
    def flatten_shape(shape):
        if isinstance(shape, list):
            if len(shape) == 1 and isinstance(shape[0], list):
                return flatten_shape(shape[0])
            return [flatten_shape(s) for s in shape]
        return shape
    data['shape'] = flatten_shape(data['shape'])

tensorflow.keras.layers.InputSpec(**data)