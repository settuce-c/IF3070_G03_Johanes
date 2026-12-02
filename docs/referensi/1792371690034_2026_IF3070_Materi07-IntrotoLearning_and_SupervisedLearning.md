

IF3070 Dasar Inteligensi Artifisial
## Institut Teknologi Bandung
Introduction to Learning and Supervised Learning
Semester I TA 2026/2027

## Outline
•Review:
•What is AI
•Intelligent Agent: PEAS, Property of Task Environment
•Local Search
•Adversarial Search
•Constraints Satisfaction Problem (CSP)
•Introduction to Knowledge Based Systems (KBS)
•Rule Based Systems (RBS)
•Introduction to Learning
•Supervised Learning
## 2

## Problem Solving Agent &
## Knowledge Based Agent
## 3
Percepts used to get solution (acting)
•Problem Solving Agent
•Design:  formulate problem →search solution →execute
•Agents know world dynamics, states are finite, deterministic, optimal
state value
•Knowledge-based Agent
•Agents know world dynamics, states are infinite, deterministic
•Design: knowledge base + inference engine
•Manual knowledge acquisition (for knowledge base):
elicitation + representation

## Learning
## KBA
with
## Learning
## Super-
vised
## Learning
Intro to
## Data
## Science
kNN
## Decision
## Tree
## Learning
LogResSVM
## Bayes
## Net
## Unsuper
vised
## Learning
## 02
## 4

## Knowledge Acquisition Bottleneck
## 5
•Knowledge elicitation:
•slow speed
•Inability of expert to express the knowledge they posses
•Knowledge representation: knowledge mismatch
•Perbedaanstrukturpengetahuanpakardanstrukturpengetahuanprogram
http://www.profoundlearning.com/Content/EducationSolutions/educationKnowledgeTransfer.html
expert

## Knowledge-based Agentwith Learning
## 03
Starting with an
empty knowledge-
base
Agent designer can
TELL sentences one
by one
agent knows how to
operate in its
environment
Learning allows agent to operate in initially
unknown environments
Learning improves its performance on future
tasks after making observation about the world
## 6

## Why Need Learning?
## 7
•i.e., when designer lacks omniscience,
agent doesn’t know world dynamics
Learning is essential for
unknown environments,
•i.e., expose the agent to reality rather
than trying to write it down
Learning is useful as a system
construction method,
•Learning from observations,
Feedback for improving the agent’s
ability to act in the future
Learning modifies the agent's
decision mechanisms to improve
performance
## 04

KBA with Learning = Learning Agent
## 8
Russ ell, S. J., & Norvig, P.
## (2010). Artificial
Intelligenc e-A Modern
Approac h, T hird
## International Edition.
selecting external
actions (general
agent)
making
improvements
how well
the agent
is doing
suggest the
exploratory
actions
## 05

Design of A Learning Element
## 9
Which component
of performance
element are to be
learned
Availability of prior
knowledge
What feedback is
available to learn
these components
## What
representation is
used for the
components
Learning: changesin the system that are adaptivein the sense that they
enable the system to do the task or tasks drawn from the same population
more efficientlyand more effectivelythe next time.
## 06

Taxi Driver Agent: PE& Feedback
## 10
•Brake decision:
•f: states →boolean(brake or not)
•Feedback: instructor shouts
•Buses recognition:
•f: images →boolean
•Feedback: labeling bus images
•Good/bad traffic day recognition
•Develop own concepts
•No feedback
•Desirable/undesirable behavior recognition
from tip indication
•Feedback: tip from customer at the end of
journey
http://www.gettyimages.com/detail/83988175/Stone
http://w ww
## .stahle.co
m/
## 07

Learning Typebased on Feedback
## 11
•Unsupervised learning(no feedback):
•Diberikan: set of example, no labeling
•Kelompokkanexample ke“natural” clusters
•Contoh: good/bad traffic day recognition
•Supervised learning:
•Diberikan: set of example, correct answers
for each example (example label) →I/O
pairs
•Prediksioutput dariinput barudengan
menggunakan fungsi hasil learning yang
memetakan input ke output
•Contoh: brake decision, bus recognition
•Reinforcement learning:
•Agen: observasi→action
## {rewarded/punished}
•Pilihaksidgnmemaksimalkanreward
•Contoh: behaviorrecognition by tip
indication
•Given set of examples without label, detect
potentially useful clusters of input examples.
E.g. god/bad traffic day recognition.
## Unsupervised
## Learning
(no feedback)
•Given set of examples (input-output pairs),
learns a function that maps from input to
output. E.g. brake decision
## Supervised Learning
•Agent learns from a series of reinforcements
(rewards or punishments). It is up to agent
to decide which if the actions prior to the
reinforcement were most responsible for it.
## Reinforcement
## Learning
## 08

## Summary
## 09
KBA with
learning =
learning agent
Why: unknown
environment, system
construction method,
improve performance
Design learning
element: which
PE, prior knowl,
feedback,
representation
Learning type:
supervised,
unsupervised,
reinforcement
## Supervised Learning
## 12

## Supervised Learning
## 13
I/O pairs
Training set
<data, label>
## Inductive
## Learning
Target function f: data -> label
Hypothesis h
h ≈ f
## Predict
## Unseen
data
label
## 03

## Supervised Learning (2)
## 14
•Learn a function from training data
•Input: training-set <data, label> →<x,y>
•Functionoftarget learning: f: x→y
•Problem: find a hypothesis h s.th ≈ f
•Learninga(possiblyincorrect) generalfunctionorrulefromspecific
input-outputpairsiscalledinductivelearning
•Not analyticalordeductivelearning

## Supervised Learning(3)
## 15
•Process: inductive learning
•Learningoutput: h (class description)
•f: x →y
•Functionfcanbestochastic: P(Y|x)
•Learningproblem:
•Classification: domain (y) isafiniteset ofvalues(boolean, classes)
•Regression: domain (y) isnumber(temperature, stockprices)
•Usage: classify unseen data based on class description

## Fish Packing Plant
Fish packing plant
wants to automate
the process of
sorting incoming
fish on a conveyor
belt according to
species.
## 16
## 04

## Fish Classification Agent
## 17
•Comp. of PE: fish classification
•Feedback: labeling fish
•Klasifikasi: model klasifikasi
•Hasil supervised learning

Duda dkk, 2001
## Enhancement
## Segmentasi
## Resize
## 18
Dataset Construction (Preprocessing)

Fish features
•Piksel
•Descriptor based on : color, shape, textures
Find physical differences between the two types of fish:
•Length
•Lightness
•Width
•Number and shape of fins
•Position of the mouth,
## •...
## 19

## Tentative Model: Length Feature
Suppose somebody at the fish plant tells us that a sea bass is generally
longer than a salmon.
From histograms, sea bass are longer
than salmon, on average, but it is clear
that this single criterion is quite poor;
No matter how we choose l∗, we cannot
reliably separate sea bass from salmon
by length alone.
The value l∗marked will lead to the
smallest number of errors, on average.
## 20

## Tentative Model: Lightness Feature
## 21
The resulting
histograms are much
more satisfactory —
the classes are much
better separated.

## Misclassification
salmon in “sea bass” cansvs sea bass in “salmon” cans?
## 22

Tentative Model: Lightness and Width
## Feature
## 23
lightnesswidthcategory
## 1.514.6salmon
7.315Sea bass
## ...

Rule based on 2 Features
Given decision boundary,
the following rule for
separating the fish: Classify
the fish as sea bass if its
feature vector falls above
the decision boundary
shown, and as salmon
otherwise.
## Y=a*width+b*lightness+c
## 24

## Tentative Complex Model: Training Accuracy
## 100%
## 25
●While such a decision may lead
to perfect classification of our
training samples, it would lead
to poor performance on future
patterns.
●The novel test point marked ? is
evidently most likely a salmon,
whereas the complex decision
boundary shown leads it to be
misclassifiedas a sea bass.

## Optimal Model: Better Generalization
## 26
The decision boundary shown
might represent the optimal
tradeoff between
performance on the training
set and simplicity of classifier.

## Curve Fitting: Example
## 27

## Curve Fitting: Example 2
## 28

Bias vs Variance
## 29

Modeling using Supervised Learning
lightnesswidthcategory
## 1.514.6salmon
7.315Sea bass
## ...
## Training
data
## Preprocessing
and Feature
## Extraction
## Machine
## Learning
model
## 30

Data Set (Examples)
## 31
•Attribute-based representations
•Examples described by attribute values

## Data Mining Technique: Machine Learning
## 32
## Non-churner
churner
Learning: finding pattern
## Pattern: Function Approximation
“Real” Function
## Learning Result

## Example: Credit Scoring
## 33
•Differentiating
betweenlow-
riskandhigh-
riskcustomers
fromtheir
incomeand
savings
Discriminant:IF income> θ
## 1
AND savings> θ
## 2
THEN low-risk ELSE high-risk

Applications for Supervised Learning
## 34
Given: Training examples (x; f(x)) for some unknown function f
Find: A good approximation to f.
## Example Applications
•Handwriting Recognition
•x: Data from pen motion.
•f(x): Letter of the alphabet.

Applications for Supervised Learning
## 35
•Disease diagnosis
•x: Properties of patient (symptoms, lab tests)
•f(x): Disease (or maybe, recommended therapy)
•Face recognition
•x: Bitmap picture of person's face
•f(x): Name of the person.
•Music genre classification
•x: music file (musicXML, analog file, MIDI)
•F(x): music genre
•Sentiment analysis
•x: tweets / status facebook
•F(x): sentimen (positif/negatif)

Applications for Supervised Learning
## 36
•Spam Detection
•x: Email message
•f(x): Spam or not spam.
•Situations where there is no human expert
•x: Bond graph for a new molecule.
•f(x): Predicted binding strength to AIDS protease molecule.
•Situations where humans can perform the task but can't describe how they do it.
•x: Bitmap picture of hand-written character
•f(x): Asciicode of the character
•Situations where the desired function is changing frequently
•x: Description of stock prices and trades for last 10 days.
•f(x): Recommended stock transactions
•Situations where each user needs a customized function f
•x: Incoming email message.
•f(x): Importance score for presenting to user (or deleting without presenting).

## Summary
## Supervised
learning: inductive
learning, find
hypothesis
Classification vs
regression
Hypothesis to
predict unseen
data
Fish packing plant:
case study
## 15
Intro to Data Science
## 37

## 38
## Thank You