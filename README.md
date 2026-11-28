## Homemade Machine Learning Library

My own homemade barebones_ml neural network and machine learning library written in python using just NumPy.

I used this library in some of my projects:
- [an ai image approximation algorithm](https://github.com/IAmDaanE/ai-image-approximation)
- [an ai function approximation algorithm](https://github.com/IAmDaanE/ai-function-approximation)
- [an ai mnist digit recognition model](https://github.com/IAmDaanE/ai-digit-recognition)

---

<img width="1464" height="912" alt="Schermafbeelding 2026-10-17 174931" src="https://github.com/user-attachments/assets/355bf6c8-ea1a-4e07-8663-2cb40fa82d6f" />

*the visualization window*

## About the Project

It contains Loss functions, Activation functions, Learning Rate decay functions and multiple ways to initialize weights randomly when creating the network. It has a nice visualization system made with pygame to see the neural network and its weights changing and a graph of the loss convergence as training progresses. I plan on adding a Convolutional layer as well in the future for computer vision purposes.

## Getting Started

### Installation

**Requires:** Python 3.9 - 3.13  
Run this command (preferably using a virtual environment):

```
pip install git+https://github.com/IAmDaanE/bare-bones-ml.git@master
```

### Usage

Importing
```python
import barebones_ml as bbml
```
Creating a neural network
```python
network = bbml.Network(bbml.losses.mse)
network.add(bbml.Layer(1, 16, bbml.Activations.ReLu))
```
Doing a forward pass
```python
outputs = network.forward(inputs)
```
Calculating loss
```python
loss = network.loss_function(outputs, target_outputs)
```
Doing a backward pass
```Python
network.backward(loss)
```

## License

This project is open-source and available under the MIT License.
