## Ch1

* Rule을 학습하는 머신 러닝. data에서 representations을 학습한다.

* 얼마나 'deep'해야 기존 neural network과 다른 DL인가?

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
> <u>전반적인 이해</u>: 저자는 DL을 hyper-space(?)에서의 기하학적 거리 최소화의 문제라고 얘기를 한다. 책 후반부에는 종이에 두 점을 찍고 종이 꾸겨서 거리 최소화하는 것에 비유도 한다. 블랙박스 같은 느낌 받는 것을 줄이기 위한 것 같기도하고, 맞는 얘기이기도 할 것이다. <p>
> <u>경쟁 알고리즘</u>: 그리고 실전 문제에서 듣보잡인 gradient boosting이 여전히 더 우수한 성능을 보여주며 kaggle 경쟁에서 우승 한다는 얘기에서는 혼란이 가중된다. gradient boosting의 강점 분야를 점점 DL이 더 잠식해서 그냥 DL이 왕이 되는 심플한 상황이 얼른 오길 기대한다.<p>
> <u>DL 장점</u>: DL 장점으로 feature engineering이 없어서 사용상 용이한 것을 들고, 마치 end-to-end인 것 같은 얘기를 적었는데, 실제 좋은 성능을 보여준 DL 네트워크 아키텍쳐는 end-to-end가 아니고 여기저기 복잡하게 기술을 섞은 느낌같은 느낌을 받은 적이 있다.<p>
> <u>여전한 궁금증</u>: 얼마나 deep 해야하는지는 여전히 궁금하다. Mnist data로 하면 정말 얕게 shallow network가 잘작동하고 많이 층을 10층 정도만 늘여도 성능이 오히려 좀 나빠지는 것 같은 짧은 경험밖에 없기 때문이다. 

## Ch2

## Ch3

## Ch4