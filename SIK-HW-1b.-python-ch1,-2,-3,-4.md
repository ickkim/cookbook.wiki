## Ch1

* Rule을 학습하는 머신 러닝. data에서 representations을 학습한다.

* 얼마나 'deep'해야 기존 neural network과 다른 DL인가?

overfitting을 막는 중 가장 많이 쓰이는 방법은 네트워크를 좀 작게 만드는 것이라고 한다. 너무 deep한 것도 역효과가 날 수 있다는 얘기다. mnist 데이터로 테스트를 해본 결과 레이어가 10개 가량으로 늘어나면서 오히려 test set 평가 정확도가 떨어졌다. 

* Target과 Prediction의 hyper-dimension(?) 기하학적 거리를 최소화한다.

* Fig 1.9는 좋은 요약 표현.

* SVM(90년대초) 같은 kernel method는 classification을 위한 hyperplane을 학습한다. 이론적으로 탄탄하고, 분류 문제에 강하다. 하지만 large data을 다루기 어렵고, 이미지 분류에 성능이 별로였다. shallow method라 feature를 선행단에서 수작업으로 뽑아줘야하는 문제가 있다. 

* 머신러닝 경쟁 플랫폼인 Kaggle.com에서는 decision trees로 random forest(2010-2014까지 최고 선호)과 gradient boosting(2014 이후 선호 1위 for structured data & shallow learning problems. 툴로는 XGBoost library를 잘써라)이 딥러닝과 함께, 또는 그 이상으로 많이 쓰인다고 들었다. 이들의 퍼포먼스가 어떻게 충분히 좋고, 어떤 면이 DL이 여전히 우월한가? DL은 gradient boosting보다 인식 쪽에서 강하다.(툴로는 Keras를 잘써라.)

* 2012년부터 CNN이 ImageNet의 이미지 분류에 참가해서 휩쓸게된다. 기존의 74.3% 분류 정확도를 83.6%(2012년)~96.4%(2015년)으로 올려놓고 완전히 해결된 문제로 대회를 종료시켜버렸다. 

* DL 강점: 성능 우수. 선행단 feature engineering이 없는 완전 자동.

* 여러개의 shallow network을 붙여서 같은 성능 만들기 어렵다. 두가지 우수한 이유는 다음과 같다. 일체화된 DL가 jointly 학습하여 아주 복잡한 representations이 developed되는 것과 네트워크의 일부가 약간 바뀔 때 전체가 자동으로 맞춰지는 게 우수 성능의 이유인 것 같다. 

* Why now? 알고리즘 상의 이유: 1. activation functions 2. weight-initialization schemes 3. optimization schemes, e.g. RMSProp, Adam  

> 감상: <p>
> DL의 전반적인 이해, 장점, 경쟁 알고리즘을 다루었다. <p>
> <u>전반적인 이해</u>: 저자는 DL을 hypothesis-space(?)에서의 virtual 기하학적 거리 최소화 문제라고 얘기를 한다. 2장에는 종이에 두 점을 찍고 종이 꾸겨서 거리 최소화하는 것에 비유가 있다. 블랙박스 같은 느낌 받는 것을 줄이기 위한 것 같기도하고, 맞는 얘기이기도 할 것이다. <p>
> <u>경쟁 알고리즘</u>: 그리고 실전 문제에서 (random forest를 개량한?) 듣보잡 머신러닝 기술 gradient boosting이 여전히 더 우수한 성능을 보여주며 kaggle 경쟁에서 우승 한다는 얘기에서는 혼란이 가중된다. gradient boosting의 강점 분야를 점점 DL이 더 잠식해서 상황이 단순해지면 좋겠다..<p>
> <u>DL 장점</u>: DL 장점으로 feature engineering이 없어서 사용상 용이한 것을 들고, 마치 end-to-end인 것 같은 얘기를 적었는데, 실제 좋은 성능을 보여준 DL 네트워크 아키텍쳐는 end-to-end가 아니고 여기저기 복잡하게 기술을 섞은 느낌같은 느낌을 받은 적이 있다.<p>
> <u>여전한 궁금증</u>: 얼마나 deep 해야하는가?. 개인적으로 mnist data로 하면 정말 얕게 shallow network가 잘작동하고 많이 층을 10층 정도만 늘여도 성능이 오히려 좀 나빠지는 것 같은 짧은 경험만 있다. overfitting을 막는 중 가장 많이 쓰이는 방법은 네트워크를 좀 작게 만드는 것이라고 한다. data에 맞지않게 너무 deep한 network를 학습시키는 것은 역효과가 낼 수 있다는 얘기다. mnist 데이터로 테스트를 해본 결과 레이어가 10개 가량으로 늘어나면서 오히려 test set 평가 정확도가 떨어졌다.  

## Ch2. DL의 수학적 빌딩 블럭
기존과 신경망에서 층을 두텁게 못했던 점을 극복한 것은 backpropagation이 원활히 이뤄지는 점이라고 들었다. 

이 장에서는 Tensor, backpropatation, gradient descent를 설명한다.

<u>Tensor</u>

텐서플로우에서 입력 구성할 때 [[ , ],1] 식으로 생략한 경우가 있었던 것 같은데, 그 점이 헷갈리는 것만 
분명하게 하면 될 거 같다. 그리고 keras에서는 그런 문제가 좀 더 없는 것 같기도하다.

이미지는 4차원, 영상은 5차원.

---
<u>SGD</u>

mini-batch Stochastic gradient descent (SGD)를 개략 이해하고, step 적정 사이즈의 step 필요성을 받아들인다. 


## Ch3. Neural network 시작
DL의 구성을 설명한다. DL 용어들을 알아두고, 적은 데이터를 효과적으로 쓸 수 있는 방법을 알아두자.

---

<u>Layers:</u> 뉴런 (= 노드)으로 이루어진 층

---

<u>Models:</u> networks of layers

---

<u>loss function:</u> 최적화를 위한 기초 구성

확률값을 다룰 때 최적인 cross-entropy가 대략 어떤 형태인 정도 파악하는 게 도움이 될 것 같다.

추정 확률 분포와 ground-truth(target) 확률 분포의 유사한 정도를 확인하는 함수 구성이다.

---
<u>activation function:</u> n-th layer에서 (n+1)-th layer로 넘기는 값을 0~1 사이의 값으로 정리해주는 역할.

activation funciton이 nonlinear해야 linear한 결과만 내지 않는 의미있는 학습이 된다.
 
그리고 activation funciton의 미분값이 0에 가까워지면 학습이 안이뤄어진다.
 
이를 극복할 수 있는 relu는 nonlinear하면서도 양의 영역에서 미분값이 0이 되지 않아 학습에 도움이 된다고 한다.

이제는 음의 영역에서도 상수의 미분값을 가지는 leaky relu의 강점이 뭔지 알고 써봐야겠다.

* <u> softmax: </u> 분류가 학습 목적인 네트워크에서 마지막 layer에서 분류로 이끄는 activation function(맞나?)

---

<u> epoch: </u> 한 세기. 여러차례 훈련하는 구분으로 사용

---

<u> 1 hot encoding: </u> 숫자 표현의 예. 3 = 0001000000 로 표현하는 방법.

---

<u> dropout: </u> overfitting을 막는 방법 중 하나로 뉴런들을 솎아내서 학습이 더 잘이뤄지게 하는 방법.

---

데이터가 양이 적을 경우, k-fold validation을 도입하자.

## Ch4
머신러닝의 종류 중 self supervised learning의 대표적인 예로 autoencoders를 들었다. 그리고 다음에 나오는 영상 장면이나 다음 문자/문장을 예상하는 것도 그 분류로 넣었다. 후자는 뭔 말인지... 어쨋건 분류가 중요한 건 아닐 것이다.

---

DL 데이터 준비는 의미가 있다.

특히 K-fold cross-validation은 꼭 사용해보게 될 것이다. 그리고 iterated K-fold validation과의 구별도 했다.

텐서로 데이터를 준비하는 vectorization과 0과 1사이의 값으로 만들고 모든 값이 대략 같은 범위 안에 두는 value normalization도 반드시 필요한 작업이다. 잃어버린 값을 0으로 두고, 모든 데이타가 빈틈 없이 있더라도 일부러 비우고 0을 대입해두는 것은 missing data 값을 실제로 처리할 능력을 가진 network를 만드는데 필요한 작업인 것 같다.

---

overfitting을 막는 방법으로 뉴런(노드) 몇 개를 비활성화하는 dropout만 알고 있었는데, 가장 많이 쓰이는 방법은 네트워크를 좀 작게 만드는 것이라고 한다. 너무 deep한 것도 역효과가 날 수 있다는 얘기다.

다음으로는 entropy가 작은 simpler model이 더 정확하다고 하고, 훈련 중에 cost값을 weight value에 비례해서 더 더해주는 L1, L2 regularization이 정확도를 올리는 방법이라고 하는데 잘모르겠다.

---

최적화와 일반화 사이에 적당한 네트워크를 찾아야 최적의 훈련된 네트워크라고 할 수 있기 때문에,

항상 layer 추가, 더 큰 layer, more epoch 동안 훈련으로 과적합되는 선까지 지나고,

그 다음에 overfitting을 없애게 단순화 과정을 거치는 것이 좋다고 한다.

