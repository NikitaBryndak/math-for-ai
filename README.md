# math-for-ai

Group coursework for IN3063 Programming and Mathematics for AI.

Task 1 is a multi-layer neural network built from scratch with NumPy.
It predicts house prices, and a second model sorts houses into price bands.

Task 2 will be a deep learning model built with PyTorch.

## Team

Group number to be added.

|         Name        |                            GitHub                           |
|---------------------|-------------------------------------------------------------|
| Nikita Bryndak      | [NikitaBryndak](https://github.com/NikitaBryndak)           |
| Elizabeta Leontyeva | [ElizabethCherrie](https://github.com/ElizabethCherrie)     |
| David Cherry        | [Daviddc04](https://github.com/Daviddc04)                   |
| Dimitar Premyanov   | [dimitarpremyanov](https://github.com/dimitarpremyanov)     |

## Repository layout
| Path                                       | What it is                                                                                                                                                                                                              |
|--------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `task1/data/AmesHousing_original.csv`      | The Ames Housing data file used in Task 1.                                                                                                                                                                              |
| `task1/src/layers/layer.py`                | `Layer`, the base class every layer builds on.                                                                                                                                                                          |
| `task1/src/layers/activation_functions.py` | The activation layers for part 1b. Sigmoid, ReLU and Softmax, plus Identity for the regression output and Leaky ReLU as an extra optional function.                                                                     |
| `task1/src/layers/dropout.py`              | Inverted dropout for part 1c, with forward and backward passes. It only drops values during training and passes them through unchanged at test time.                                                                    |
| `task1/src/optimisers/optimiser.py`        | `Optimiser`, the base class every optimiser builds on. It stores the learning rate and defines `step`.                                                                                                                  |
| `task1/src/optimisers/sgd.py`              | Stochastic gradient descent for part 1d. Moves every parameter against its gradient, in place.                                                                                                                          |
| `task1/src/preprocessing/clean.py`         | Data cleaning for part 1a. Loads the data, removes the ID columns and the 5 very large houses, labels features a house doesn't have as Absent, and fixes the gaps, contradictions and typos that don't need estimating. |
| `task1/task1.ipynb`                        | The Task 1 notebook. It runs the code in order and shows the results, starting with the checks that found each problem in the data and the cleaning steps that fix them.                                                |
| `task1/tests/test_activation_functions.py` | Tests for the activation layers. They check what each layer's forward pass gives, and compare each backward pass with a numerical estimate of the gradient.                                                             |
| `task1/tests/test_dropout.py`              | Tests for dropout, including a gradient check of dropout chained with the activation layers.                                                                                                                            |
| `task1/tests/test_sgd.py`                  | Tests for SGD. They check one step, that the update is in place, and that repeated steps find the minimum of a simple curve.                                                                                            |
| `task1/tests/test_clean.py`                | Tests for the cleaning steps, run on the real data file.                                                                                                                                                                |

Task 2's code and notebook will be added as the group finishes them.

## How the Task 1 layers work
to be added!

## Requirements

- Python 3
- NumPy 1.17 or newer
- pandas 2.0 or newer, for loading and cleaning the data
- matplotlib, for the plots in the notebook
- Jupyter, to run the notebook

Install them all with

```
pip install numpy pandas matplotlib notebook
```

If pip isn't found, use py -m pip on Windows or python3 -m pip on Mac and Linux.
PyTorch will be added to this list for Task 2.

## Data

Task 1 uses the Ames Housing dataset, compiled by Dean De Cock and published in the Journal of Statistics Education in 2011.
The full dataset covers 2,930 house sales in Ames, Iowa, between 2006 and 2010.

- [Data file](https://jse.amstat.org/v19n3/decock/AmesHousing.txt)
- [Column descriptions](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt)
- [Paper](https://jse.amstat.org/v19n3/decock.pdf)


## How to run

The Task 1 notebook is `task1/task1.ipynb`. It runs the code in order and shows the results.
Open it in Jupyter or in VS Code, and run the cells from the top.
Task 2's notebook will be listed here once it's added.

To run the tests, go to the repo folder and run

```
python -m task1.tests.test_activation_functions
python -m task1.tests.test_dropout
python -m task1.tests.test_sgd
python -m task1.tests.test_clean
```

If python isn't found, use py on Windows or python3 on Mac and Linux.
It prints one line per test and ends with a message saying all checks passed.
