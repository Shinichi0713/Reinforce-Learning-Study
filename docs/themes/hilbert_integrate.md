


## ヒルベルト積分（Hilbert's Invariant Integral）とは

ヒルベルト積分は、**変分法**において、極値曲線（extremal）の「場（field）」を使って構成される**経路に依存しない**線積分です。David Hilbert によって導入され、Weierstrass の十分条件の証明や Hamilton-Jacobi 理論との橋渡しとして重要な役割を果たします。


### 定義

汎関数

$$J[y] = \int_a^b L(x, y, y')\, dx$$

を考えます。ある領域 $D$ 上に極値曲線の場が張られており、その場の各点 $(x, y)$ における傾きを $p = p(x, y)$ とします。このとき、曲線 $\gamma$ に対する**ヒルベルト積分**は次のように定義されます。

$$I^*(\gamma) = \int_\gamma \Big[ L(x, y, p) - p\, L_p(x, y, p) \Big]\, dx + L_p(x, y, p)\, dy$$

ここで $p = p(x, y)$ は場の傾き関数（slope function）です。

![1798493577557](image/hilbert_integrate/1798493577557.png)

### 最大の特徴：経路に依存しない（不変性）

この積分の核心は、**始点と終点が決まれば、どのような経路をとっても積分値が同じになる**ということです。

$$I^*(\gamma_1) = I^*(\gamma_2) \quad \text{（$\gamma_1, \gamma_2$ は同じ端点を結ぶ任意の曲線）}$$

これは、被積分関数が**閉じた微分形式（closed differential form）**になっているためです。場が極値曲線から構成されていることで、

$$\frac{\partial}{\partial y}\Big[L - p\,L_p\Big] = \frac{\partial}{\partial x}\Big[L_p\Big]$$

が成立し、単連結領域上ではこの微分形式は完全微分（exact）となります。 [Encyclopedia of Mathematics](https://encyclopediaofmath.org/wiki/Hilbert_invariant_integral)

### なぜ「不変」と呼ばれるのか

上の図（hilbert_integral.png）を見てください。

- 薄い水色の線群が**極値曲線の場**（extremal field）を表しています。
- 赤い実線は場に含まれる**極値曲線**（extremal）です。
- 緑の破線は場の中を通る**任意の曲線** $\gamma$ です。

始点 $P_0$ から終点 $P_1$ まで、赤い極値曲線を通っても、緑の任意の曲線を通っても、ヒルベルト積分の値は同じになります。

特に、曲線が場の中の極値曲線に沿っているときは $dy = p\,dx$ となるので、

$$I^* = \int L(x, y, p)\, dx = J[y]$$

つまり、ヒルベルト積分は**元の汎関数 $J$ と一致**します。一方、極値曲線でない任意の曲線に対しても、ヒルベルト積分は同じ値を与えます。これが Weierstrass の $E$-関数を使って極値が最小（または最大）であることを証明する際の鍵となります。 [Math 2.0](https://tamnd.github.io/math2/wiki/hilberts-invariant-integral-definition/)

### Hamilton-Jacobi 方程式との関係

ヒルベルト積分を正準変数

$$p_k = \frac{\partial L}{\partial \dot{x}^k}$$

で書き換えると、

$$I^* = \int dS = \int \left[ -H(t, x^i, p_i)\, dt + \sum_{k=1}^n p_k\, dx^k \right]$$

となり、ここから **Hamilton-Jacobi 方程式**

$$\frac{\partial S}{\partial t} + H\left(t, x^i, \frac{\partial S}{\partial x^i}\right) = 0$$

が自然に導かれます。つまり、ヒルベルト積分は変分法と Hamilton 力学の間の最も自然な接続を与えます。 [Encyclopedia of Mathematics](https://encyclopediaofmath.org/wiki/Hilbert_invariant_integral)



