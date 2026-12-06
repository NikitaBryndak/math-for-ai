# math-for-ai

Group coursework for IN3063 Programming and Mathematics for AI.

Task 1 is a multi-layer neural network built from scratch with NumPy. 
It predicts house prices, and a second model sorts houses into price bands. 

Task 2 will be a deep learning model built with PyTorch.

## Team

Group number to be added.

|        Name         |       GitHub                                            |
|---------------------|---------------------------------------------------------|
| Nikita Bryndak      | *to be added*                                           |
| Elizabeta Leontyeva | *to be added*                                           |
| David Cherry        | *to be added*                                           |
| Dimitar Premyanov   | [dimitarpremyanov](https://github.com/dimitarpremyanov) |
|---------------------|---------------------------------------------------------|

## Repository layout

|            Path                      |                      What it is                               |
|--------------------------------------|---------------------------------------------------------------|
| `requirements.txt`                   | The Python packages the code needs.                           |
| `task1/base.py`                      | `Layer`, the base class every layer builds on.                |
| `task1/activation_functions.py`      | The activation layers for part 1b. Sigmoid, ReLU and Softmax, |
|                                      |  plus Identity for the regression output and Leaky ReLU as an |
|                                      |  extra optinal function.                                      |
| `task1/test_activation_functions.py` | Tests for the activation layers. They check what each layer's |
|                                      |  forward pass gives, and compare each backward pass with a    |
|                                      |  numerical estimate of the gradient.                          |       
|--------------------------------------|---------------------------------------------------------------| 

Task 2's code and the notebooks will be added as the group finishes them.

## How the Task 1 layers work
to be added!
## Setup

You need Python 3. 
From the repo folder, install the packages with

```
pip install -r requirements.txt
```

If pip isn't found, use py -m pip on Windows or python3 -m pip on Mac and Linux.
The code so far only needs NumPy. PyTorch will be added to the list for Task 2.

## Data

Task 1 uses the Ames Housing dataset, compiled by Dean De Cock and published in the Journal of Statistics Education in 2011. 
The full dataset covers 2,930 house sales in Ames, Iowa, between 2006 and 2010.

- [Data file](https://jse.amstat.org/v19n3/decock/AmesHousing.txt)
- [Column descriptions](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt)
- [Paper](https://jse.amstat.org/v19n3/decock.pdf)


## How to run

Each task will have one notebook that runs the code and shows the results. 
They will be listed here once they are added.

To run the tests, go to the repo folder and run

```
python task1/test_activation_functions.py
```

If python isn't found, use py on Windows or python3 on Mac and Linux.
It prints one line per test and ends with a message saying all checks passed.