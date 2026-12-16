import pickle
import re
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/99a5ea2b07f3d0cea844373915fc46534a40ad01.p', 'rb'))

while True:
    try:
        tensorflow.keras.layers.GRU(**data)
        break
    except ValueError as e:
        match = re.search(r"\{'(.+?)':", str(e))
        if not match:
            raise
        data.pop(match.group(1), None)