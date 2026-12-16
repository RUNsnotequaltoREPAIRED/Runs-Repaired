"\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.keras.layers.SimpleRNNCell\ntf.keras.layers.SimpleRNNCell(units,activation='tanh',use_bias=True,kernel_initializer='glorot_uniform',recurrent_initializer='orthogonal',bias_initializer='zeros',kernel_regularizer=None,recurrent_regularizer=None,bias_regularizer=None,kernel_constraint=None,recurrent_constraint=None,bias_constraint=None,dropout=0.0,recurrent_dropout=0.0,**kwargs)\n"
timesteps = 100
input_features = 32
output_features = 64
inputs = tf.random.normal(shape=(timesteps, input_features))
cell = tf.keras.layers.SimpleRNNCell(units=output_features)
state = cell.get_initial_state(batch_size=1)
(output, state) = cell(inputs, state)