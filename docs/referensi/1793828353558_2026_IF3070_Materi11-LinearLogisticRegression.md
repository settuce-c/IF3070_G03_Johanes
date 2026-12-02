

IF3070 Dasar Inteligensi Artifisial
## Institut Teknologi Bandung
## Linear Regression & Logistic Regression
Semester I TA 2026/2027

## Outline
•Review:
•Learning Agent
•Introduction to Data Science
## •CRISP-DM
•Data Understanding
•Data Preparation
•K-Nearest Neighbor
•Naive Bayes
•Decision Tree Learning
•Linear Regression
•Logistic Regression
## 2

## 3
## Linear Regression

## Regression: Introduction
As an example, we are a real estate agent, and in charge of selling a new house. We don’t
know the price, and we want to infer it by comparing it with other houses. We look at
features of the house which could influence the house, i.e. number of rooms. At the end of
the day, what we want is a formula on the featurewhich gives us the price of the house, or
at least an estimate for it.
https://livebook.manning.com/book/grokking-machine-learning/3-1-the-problem-we-need-to-predict-the-price-of-a-house/v-4/44
train
## 4

## Linear Relationship
●The price of the house is dependent variableor response, and
number of rooms is independent variableor regressor or predictor.
●A reasonable form of a relationship between the response Y and the
regressor x is the linear relationship: Y = β
## 0
## +β
## 1
x
https://livebook.manning.com/book/grokking-machine-learning/3-1-the-problem-we-need-to-predict-the-price-of-a-house/v-4/44
β
## 0
is the intercept and
β
## 1
is the slope
## 5

Regression: Predict Response Y based on Regressor x
price=100+50*4=300
https://livebook.manning.com/book/grokking-machine-learning/3-1-the-problem-we-need-to-predict-the-price-of-a-house/v-4/44
## 6

## Regression Modeling: Example
## 7
Sumber: DTS -Thematic Academy 2021 -Regresi

## Simple Linear Regression: Training
## 8
y=125.49+39.14x

## Multivariate Linear Regression:
## Training & Testing
## 9

## Estimating Parameters: Least Square Estimator
●Objective function: minimize sum of the squares of the residuals/errors (SSE)
## =σ
## XY
## /σ
## 2
## X
## 10

## 11

## Implement From Scratch: Simple Linear
## Regression
## 12

## Linear Regression: Supervised Learning
Learning a (possibly incorrect) general function from specific input-output pairs
## 13
I/O pairs
Training set
<data, label>
## Least Square
## Estimation
Hypothesis h
h ≈ f
## Predict
## Unseen
data
label
y=64.98+11.37x1
## +7.26x2+9.58x3
y=64.98+11.37x1
## +7.26x2+9.58x3

## Linear Regression: Testing
## 14
Multivariate: y=64.98+11.37x1+7.26x2+9.58x3
## Univariate:
y=125.49+39.14x

Linear Regression -LSE: Summary
## 15
Target functionis estimated by
hypothesisas a linear function of X:
h
## ힱ
## (x)=ힱ
## 0
## +ힱ
## 1
x
## 1
## +...+ힱ
n
x
n
## =휮ힱ
i
x
i
, i in [0..n]
→ h
## ힱ
## (x) = ힱ
## T
## .x
Cost functionJ(ힱ) assigns a large cost
to bad predictions h(x) and small cost
to good predictions h(x). For LSE, we
used sum of squares errors (SSE).
## If 훁
## J
(ힱ)=0 is unable to solve, use iterative numerical methods. The simplest
method is gradient descent.
Find good ힱ(parameters or weights): ힱ*=argmin J(ힱ)
Analytical solution: find ힱthat solve 훁
## J
## (ힱ)=0.

## 16
## Logistic Regression

## Regression Analysis
## 17
Findingthe best relationship between
Y and x: not deterministic, random error
Quantifying the strength of that
relationship. Random error with
E(error)=0 and homoscedasticity.
Least Squared Estimation (LSE)
Predictingof the response value y
given values of the regressor x.
Walpole, R. E., Myers , R. H., Myers , S. L., & Ye, K. (2012). Probability and Statistics for
engineering and sciences.Pearson Education, 430-435.

## Classification Using Linear Regression
## 18
Example: Dataset has 200 observations (5 attributes), and the target
attribute ishon, indicating if a student is in an honors class or not.
We are able to predict the value
along the Y-axis. If Y is greater than
0.5 (above the green line), predict
that the student is in honor class
otherwise not in honor class.
Linear Model or
## Linear Discriminant Function
or Linear Classifier

## Linear Discriminant Function
## Linear Combination + Decision Rule
## 19
Discriminant function:
a linear combination of the
components of x
g(x)=w
## 0
x
## 0
+ w
## 1
x
## 1
+ · · · + w
d
x
d
= w
## T
x
Linear combination: w
## 0
x
## 0
+ w
## 1
x
## 1
+ · · · + w
d
x
d
= w
## T
x
Decision rule
RODuda, PEHart, and DGStork,PatternClas sific ation, 2nd edition, J ohnWiley& Sons , 2001
https ://www.cs.toronto.edu/~rgrosse/courses/c sc321_2018/readings/L03% 20Linear%20Classifiers.
pdf

## Hyperplane Decision Surface
## 20
Decision rule:
Decide ω
## 1
if g(x)>0and ω
## 2
if g(x)<0
g(x)=0: decision surface
ω
## 1
and ω
## 2
are target classes
Linear combination: w
## 0
x
## 0
+ w
## 1
x
## 1
+ · · · + w
d
x
d
= w
## T
x
Decision rule
RODuda, PEHart, and DGStork,PatternClas sific ation, 2nd edition, J ohnWiley& Sons , 2001

## Hyperplane Decision Surface
## 21
RODuda, PEHart, and DGStork,PatternClas sific ation, 2nd edition, J ohnWiley& Sons , 2001
Decision rule:
Decide ω
## 1
if g(x)>0and ω
## 2
if g(x)<0
g(x)=0: decision surface
ω
## 1
and ω
## 2
are target classes
Discriminant function:
g(x)=w
## T
x

## 22
## Linear
## Regression
## Logistic
## Regression
Walpole, R. E., Myers , R. H., Myers , S. L., & Ye, K. (2012). Probability and Statistics for engineering and sciences.Pearson Education, 430-435.
http://www.saedsayad.com/logistic _regression.htm
Logistic (sigmoid) function

## Logistic Regression
## 23
Coefficients in logistic
regression are in terms of the
log odds, that is, the
coefficient 0.08 implies that a
one unit change in “write”
results in a 0.08 unit change in
the log of the odds.
https ://s tats.idre.ucla.edu/stata/faq/how-do-i-interpret-
odds-ratios-in-logistic-regress ion/
Walpole et al. (2012):
Odds of success = p/(1-p)
Logistic regression estimates
the probability of classes:
y_hat=0.03x-1.33
y_hat=0.08x-5.46

## Summary: Logistic Regression
## 24
Linear model
Binary
classification
Soft classification

## Exercise
## 25
Given these linear
regression and logistic
regression models for
classification, determine
whether a student that has
write score 65 is in honors
class.
Threshold class 1 p > 0.5
y_hat=0.07x-4.85
y_hat=0.03x-1.35

Optimization Algorithm for Logistic Regression
## 26
## Stochastic Gradient Ascent

## Logistic Regression
## 27
## +1
x
## 1
x
## 2
## ...
x
d
p≥0.5
b
## 0
b
## 1
b
## 2
b
d
## ∑=b
## T
## .x
## Logistic
function
p
class

## Maximum Likelihood Estimator For Logistic
## Regression
## 28
## Formal
definition
(Elkan, 2014):
https ://c seweb.ucs d.edu/~elk an/250B/logreg.pdf
Stochasticgradient ascentis optimization method that changes the coefficient
values (as random approximation to true derivative) to increasethe log
likelihood based on a randomly chosen exampleat a time.
Stochastic gradient update of b
j
is:
Estimator that results in a maximum value for its joint probability or maximizes
the likelihood of the sample

Stochastic Gradient Ascent for Logistic
## Regression
## 29
http://www.cs.cmu.edu/~wcohen/10-605/sgd-part2.pdf
Initialize b
For t=1, ..., T:
For each example <xi,yi>:  #randomly chosen example
pi=prediction for xi using the current coefficients b
Return b
## One
iteration =
one epoch
b=[0,0,0] #b0=0; b1=0; b2=0
t=1:
## <[62,58],1>:
pi=1/(1+e
## -0
## )=0.5
b0=0+0.1(1-0.5)*1=0.05
b1=0+0.1(1-0.5)*62=3.1
b2=0+0.1(1-0.5)*58=2.9
## <[52,41],0>:
pi=1/(1+e
## -(0.05+3.1*52+2.9*41)
## )
## =1/(1+e
## -280.15
## )=1
b0=0.05+0.1(0-1)*1= -0.05
b1=3.1+0.1(0-1)*52= -2.1
b2=2.9+0.1(0-1)*41= -1.2

## Prediction
•b0= -0.05; b1= -2.1; b2= -1.2
## •D: {<[52,41],0>,<[62,58],1>}
•x1=[52,41]: p1= 1/(1+e
## -(-0.05-2.1*52-1.2*41)
## ) =1/(1+e
## 158.45
## )=1.53*10
## -69 ->
class=0 (p1<0.5)
•x2=[62,58]: p2= 1/(1+e
## -(-0.05-2.1*62-1.2*58)
## ) =1/(1+e
## 199.85
## )=1.61*10
## -87 ->
class=0 (p2<0.5)
•Akurasi training = ½ = 50%
## 30

## Summary: Logistic Regression
## 31
Model: b ∈ℜ
d+1
## Maximum Likelihood
estimator
Stochastic gradient
ascent
## +1
x
## 1
x
## 2
## ...
x
d
p≥0.5
b
## 0
b
## 1
b
## 2
b
d
## ∑=b
## T
## .x
## Logistic
function
p
class

## References
•Walpole, R. E., Myers, R. H., Myers, S. L., & Ye, K. (2012). Probability
and Statistics for engineering and sciences.Pearson Education, 430-
## 435. Chapter 11 & 12.12, 9.14
•RODuda, PEHart, and DGStork,PatternClassification, 2nd edition,
JohnWiley& Sons, 2001. Chapter 5
•Charles Elkan (2014). Maximum Likelihood, Logistic Regression, and
## Stochastic Gradient Training.
https://cseweb.ucsd.edu/~elkan/250B/logreg.pdf
•Russell, S., & Norvig, P. (2010). Artificial intelligence: a modern
approach. 3
rd
edition. Chapter 18.6.4.
## 32

## 33
## Thank You