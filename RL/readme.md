# 个人有关Reinforcement Learning的思考
强化学习在我看来跟小时候父母给你指定的奖惩表类似：
- 周末打扫家务：奖励10元
- 平时打扫家务：奖励20元
- 放学后及时做完作业：奖励100元
- 晚上好好睡觉：奖励5元
- 不写作业：打一顿
- 不睡觉：扣10元

小朋友可以根据自己所处的状态选择自己的行为，他天然的想要更多的奖励，少扣钱挨打。

根据父母（设定）好不好可以分为知道奖惩表（Q函数）和不知道奖惩表，如果知道奖惩表了，那小朋友尽量按照有奖励的，奖励多的去做就好了。如果不知道奖惩表（Q函数），那小朋友就要遭罪了，他只能不停的去试错，从而知道什么时候做什么有奖励。

在强化学习中，最重要的四个参数：
- S：状态空间，即智能体所处的状态，用于生成动作，我的理解是尽可能详细好，但是又要小心维度爆炸的风险。
- A：动作空间，即智能体能执行什么动作
- E：环境，当智能体在当前状态采取动作后，会与环境交互，得到奖励以及下一个状态。
- R：奖励，目标就是使得奖励最大化。

引入价值函数 $`V_\pi(s_t)`$ 和动作价值函数 $`Q(s,a)`$ ，其中 $`V_\pi(s_t) = G_t = \sum_a P(a|s)Q(s,a)`$
智能体的目标就是最大化累计奖励 $`G_t`$ ，$`G_t = E(r_t + \gamma r_{t+1} + \gamma^2 r_{t + 2} + ...)`$，有数学证明按照贪心算法采样动作即可最大化G。知道Q函数时可以很简单的指定策略，从而完成目标。

至于为什么使用强化学习，以及什么场景适合强化学习，我的理解是：<br>
在给你当前的环境时，一时半会想到方法给出动作（可能是因为分配，可能是因为不知道执行动作后奖励等等），那么就可以用强化学习给你策略了。

# 当不知道Q函数时
## 状态不连续，动作不连续
这里就可以采用时序差分的方法，它的核心思想是想办法知道Q函数，因此自然引出了一个简单的思想：不停的尝试。我每尝试一种s，a对应关系，相应的更新我的G函数，多试几次总会是对的。

### Q-learning算法:
$`Q(s_t, a_t) = r_t + \gamma V(s_{t + 1})`$ 因此更新公式： $`Q_{new}(s_t, a_t) = Q(s_t, a_t) + \alpha [r_t + \gamma max Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)]`$ 

其中 $`[r_t + \gamma max Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)]`$ 为时序差分，也就是相对正确的 $`Q`$ 与之前的 $`Q`$ 差值。每走一步，更新一下Q，走着走着 $`Q`$ 就对了。

当然，它的策略是 $`\epsilon`$ -贪心算法
## 状态连续，动作不连续
状态连续使得 $`Q`$ 不能再通过一步一步更新得到正确的 $`Q`$ 了，因为有无穷多个 $`Q(s, a)`$ 。因此为了解决这一问题，我们将 $`Q`$ 转化为函数的思想，找到一个函数，输入状态，输出相应动作的 $`Q`$ 值。神经网络可以很好的完成这一任务。

### DQN算法：
既然是用神经网络作为 $`Q`$ 函数，因此输入是状态，输出是各动作的 $`Q`$ 值。因此DQN算法的任务是优化参数 $`\theta`$ ，使得 $`Q`$ 网络输出的 $`Q`$ 值尽可能接近真实 $`Q`$ 值。对于一组数据batch： $` \{(s_i, a_i ,r_i,s_i^{'})\}`$ ，有N个。 损失函数为： $`J(\theta) = \frac {1}{2N} \sum _{i=1}^{N} {[Q_{\theta}(s_i, a_i)-(r_i +\gamma max Q_{\theta}(s_i^{'} , a^{'} )]^2} `$

策略是 $`\epsilon`$-贪心算法
- #### 经验回放
    为了更好的利用数据学习 $`Q`$ 网络，我们每次采样得到的 $` \{(s_i, a_i ,r_i,s_i^{'})\}`$ 可以重复利用，因为数据与算法无关，是个固定的量，算法更新的动力又是 $`r_i`$ ，与算法也没关系，所以数据可以重复利用。

- #### 双网络原因
    因为在更新过程中 $`J(\theta) = \frac {1}{2N} \sum _{i=1}^{N} {[Q_{\theta}(s_i, a_i)-(r_i +\gamma max Q_{\theta}(s_i^{'} , a^{'}))]^2} `$ ，网络要跟踪的目标就包含网络本身，因此在更新的过程中目标每一步都在改变，非常容易使得神经网络不稳定。因此采用双网络， $`{Q_{\theta}(s_i, a_i)-(r_i +\gamma max Q_{\theta ^{-}}(s_i^{'} , a^{'}))} `$ 训练网络参数 $`{\theta}`$ 每一步都更新，目标网络参数 $`{\theta ^{-}}`$ 隔几轮和 $`{\theta}`$ 同步，从而解决。

- #### 过估计问题
    TD误差的目标为 $`r_i +\gamma max Q_{\theta ^{-}}(s_i^{'} , a^{'})`$，其中就存在过高估计的问题，因为它从下一个状态中选择一个最高回报的动作，然后将这个动作的回报（最高回报）作为目标接近，神经网络在训练的过程中又存在一定的偏差，使得估计过高。解决方案是采取两套网络，一套计算最高回报的动作，一套计算动作的回报，从而缓解高估问题。<br>
    DQN优化目标为： $`r_i +\gamma Q_{\theta ^{-}}(s_i^{'} , argmax_{a^{'}}Q_{\theta ^{-}}(s_i^{'},a_i^{'}))`$ ，动作由 $`\theta ^{-}`$ 产生。<br>
    DDQN优化目标为： $`r_i +\gamma Q_{\theta ^{-}}(s_i^{'} , argmax_{a^{'}}Q_{\theta}(s_i^{'},a_i^{'}))`$ ，动作由 $`\theta`$ 产生。

- #### 探索性原理
    DQN算法具有探索性（也就是愿意尝试策略中不推荐的动作）是因为它的策略是 $`\epsilon`$-贪心算法，会按照 $`\epsilon`$ 的概率选取其他策略。

### 策略梯度算法：
强化学习总的分为两大类：1.根据价值函数制定策略。2.直接指定策略。<br>
策略梯度算法属于第二类。它的思想是利用一个神经网络，输入状态，输出动作的概率，再采样得到真的动作。与环境交互。

那么它是如何更新策略的呢，其目标为最大化： $`-J(\theta) = E_{s_0}[V^{\pi _{\theta}}(s_0)]`$ ，公式意思是求在策略 $`\pi _{\theta}`$ 下的所有 $`s_0`$ 的价值函数期望，因此求出<br>
 $`\nabla J(\theta) \propto - \sum _s \mu(s)\sum _a Q^{\pi _{\theta}}(s,a)\nabla \pi (a|s,\theta) = -E_{\pi _{\theta}}[Q^{\pi _{\theta}}(s,a) \nabla _{\theta}log \pi_{\theta}(a|s)] `$ 

- #### $`E_{\pi _{\theta}}`$ <br>

    指的是后续的值按照 $`\pi _{\theta}`$ 的条件下求期望。因为大数定律，期望可以通过采样计算，因此可以在同一种策略采样一轮，用来计算期望。公式的含义是在 $`\pi _{\theta}`$ 的策略下，$`\sum _{s,a} P(s, a)*[Q^{\pi _{\theta}}(s,a) \nabla _{\theta}log \pi_{\theta}(a|s)]`$。$`Q^{\pi _{\theta}}(s,a)`$ 是一个期望变量，它在采样的实例化就是 $`G_t`$ 每一次轮累加 $`(s_i, a_i, r_i, s^{'}_i)`$ 对应的 $`G_i \nabla _{\theta}log \pi_{\theta}(a_i|s_i)`$ 当损失函数即可完成更新。注意，因为是采样来模拟期望，因此需要较多的动作序列 $`(s_i, a_i, r_i, s^{'}_i)`$ 才能接近期望。
- #### 为什么按照这个方向能优化策略<br>

    将 $`Q^{\pi _{\theta}}(s,a) \nabla _{\theta}log \pi_{\theta}(a|s)`$ 分为两部分，$`Q^{\pi _{\theta}}(s,a)`$ 和 $`\nabla _{\theta}log \pi_{\theta}(a|s)`$ <br>
    $`Q^{\pi _{\theta}}(s,a)`$ 指的是在 $`s`$ 下采用 $`a`$ 的奖励，很直观的来说在某个状态下，肯定哪个动作的奖励多按照哪个动作方向去更新，使得策略 $`\pi _{\theta ^{'}}(a|s)`$ 更倾向于那个动作。因此那个动作的更新梯度权重为 $`Q^{\pi _{\theta}}(s,a)`$<br>
    $`\nabla _{\theta}log \pi_{\theta}(a|s)`$ 指的是更新梯度的方向向量，这个又可以继续拆开：$`\nabla _{\theta}log \pi_{\theta}(a|s) = \frac{1}{\pi_{\theta}(a|s)}\nabla _{\theta}\pi_{\theta}(a|s)`$ 。$`\frac{1}{\pi_{\theta}(a|s)}`$ 又是一个权重，用来弥补在采样过程中因为概率低采样较少的动作，它的概率越低，权重越大从而达到相对公平的更新。$`\nabla _{\theta}\pi_{\theta}(a|s)`$ 是一个方向向量，指的是参数 $`\theta`$ 按照这个方向更新会最大化 $`\pi_{\theta}(a|s)`$。<br>
    结合起来就很明确了，对每个动作的方向按照期望累加，权重是他们的回报，以及出现的概率，很合理！
- #### 探索性原理<br>

    策略梯度算法的探索性取决于它的策略是随机策略，是按照概率选择策略，因此每一个策略都可能选中，从而实现探索。再啰嗦一下，为了保证那些很稀有的动作对更新方向也有影响，权重中带有 $`\frac{1}{\pi_{\theta}(a|s)}`$。

### Actor-critic算法：
Actor-critic算法综合了策略梯度和DQN算法，策略和价值函数都是由神经网络输出，但它的本质还是基于策略的方法。由公式 $`\nabla J(\theta) \propto - \sum _s \mu(s)\sum _a (Q^{\pi _{\theta}}(s,a) - b(s))\nabla \pi (a|s,\theta)`$ 可以将 $`Q^{\pi _{\theta}}(s,a) - b(s)`$ 变为 $`r_t + \gamma V^{\pi _{\theta}}(s_{t+1})-V^{\pi _{\theta}}(s_{t})`$ 也就是时序差分的形式，因此我们需要价值函数来更新策略。因此两个网络的损失函数已经得出：
- 策略网络：$`J(\theta)=-E_{\pi _{\theta}}[(r_t + \gamma V^{\pi _{\theta}}(s_{t+1})-V^{\pi _{\theta}}(s_{t})) \nabla _{\theta}log \pi_{\theta}(a|s)]`$
- 价值网络：$`J(\omega)=\frac{1}{2}(r_t+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_t))^2`$ 注意，与DQN算法不一样的是，在这里预测的是价值函数 $`V^{\pi _{\theta}}(s)`$ 而不是动作价值函数 $`Q^{\pi _{\theta}}(s,a)`$

### TRPO算法
TRPO算法是Actor-critic算法的一种改进，为了让actor的更新步骤不要太快，错过更优的位置。

令 $`\eta(\pi) = E_{\pi}(\sum_{t=0}^{\infty}{\gamma^t r(s_t)})`$<br> 为策略 $`\pi`$ 的回报函数，那么新的策略 $\tilde \pi$ 的汇报函数可以为 <br>$`\eta(\tilde \pi) = \eta(\pi) + E_{\tilde \pi}(\sum_{t=0}^{\infty}{\gamma^t A_{\pi}(s_t,a_t)})`$<br> 其中 $A_{\pi}(s,a) = Q_{\pi}(s,a)-V_\pi(s)$ 为优势函数。<br>公式也很好理解：新策略的回报为旧策略的回报加上新策略采样上每一步的优势函数。

- 第一个技巧：将公式中期望拆为概率形式：$\eta(\tilde \pi) = \eta(\pi) + \sum_{t=0}^{\infty}\sum_s P(s_t = s|\tilde \pi)\sum_a \tilde\pi(a|s)\gamma^t A_{\pi}(s,a)$<br>
定义 $\rho_\pi(s) = P(s_0=s)+\gamma P(s_1=s)+\gamma^2P(s_2=s)+\dots$<br>
则 $\eta(\tilde \pi) = \eta(\pi) + \sum_s \rho_{\tilde\pi}(s)\sum_a \tilde\pi(a|s)A_{\pi}(s,a)$ ，<br>由于在TRPO算法中，策略改变前后变化不大，可以用以下公式近似：<br>
$L_\pi(\tilde\pi)=\eta(\pi)+\sum_s \rho_{\pi}(s)\sum_a \tilde\pi(a|s)A_{\pi}(s,a)$
- 第二个技巧：重要性采样，$\sum_a{\tilde\pi(a|s_n)A_\pi(s_n,a)}=E_{a,q}[\frac{\tilde\pi(a|s_n)}{q(a|s_n)}A_\pi(s_n,a)]$<br>
再令 $q(a|s_n)=\pi(a|s_n)$，$\frac{1}{1-\gamma}E_{s,\rho_\pi}[\dots]=\sum_s\rho_\pi(s)[\dots]$ 因此，回报函数变为：<br>
$L_\pi(\tilde\pi)=\eta(\pi)+E_{s,\rho_\pi,a,\pi}[\frac{\tilde\pi(a|s_n)}{q(a|s_n)}A_\pi(s_n,a)]$，可以推导 $L_\pi(\tilde\pi),\eta(\tilde\pi)$ 在 $\pi$ 处一阶近似，即![alt text](image.png)

算法另一个重要的点是利用KL散度衡量两个策略之间的距离，即 $D_{KL}(p||q)=\sum_{x\in\Omega}p(x)log\frac{p(x)}{q(x)}$<br>
可以证明 $\eta(\pi_{new})\geq L_{\pi_{old}}(\pi_{new})-CD_{KL}^{max}(\pi_{old},\pi_{new})$,其中 $C=\frac{4\varepsilon\gamma}{(1-\gamma)^2}$
因此，优化参数的目标变为：$max_{\theta}[L_{\theta_{old}}(\theta)-CD_{KL}^{max}(\theta_{old},\theta)]$。将惩罚项改为约束项，转化为优化问题忽略与$\theta$无关的量: $$max_{\theta}[J_{\theta_{old}}(\theta)]=E_{s,\rho_\pi,a,\pi}[\frac{\pi_{\theta}(a|s_n)}{\pi_{\theta_{old}}(a|s_n)}A_\pi(s_n,a)]$$
$$s.t. \bar D_{KL}(\theta_{old},\theta)\leq \delta$$
对目标函数一阶近似，对约束条件二阶近似，在旧策略处展开<br>
$J_{\theta_{old}}(\theta)=\nabla J_{\theta_{old}}(\theta)|_{\theta=\theta_{old}}\cdot (\theta-\theta_{old})$<br>
$\bar D_{KL}(\theta_{old},\theta)=\frac{1}{2}(\theta-\theta_{old})^T\cdot H[\bar D_{KL}(\theta_{old},\theta)]\cdot (\theta-\theta_{old})$<br>
注意此处 $\theta$ 在 $\theta_{old}$ 处两个函数都是 $0$，因此没有常数项。<br> 因此优化问题近似为 $$max_{\theta}\nabla_{\theta}J_{\theta_{old}(\theta)}\Big|_{\theta=\theta_{old}}\cdot(\theta-\theta_{old})$$
$$s.t. \frac{1}{2}(\theta-\theta_{old})^T\cdot I(\theta_{old})\cdot (\theta-\theta_{old})\leq\delta$$
构建拉格朗日函数，$\lambda$ 为拉格朗日乘子
![alt text](image-1.png)
搜索防线很简单，只需要将原来的$Q$网络求偏导，再乘$I^{-1}(\theta_{old})$即可。![alt text](image-2.png)求出步长。算法有些小技巧，利用共轭梯度法求方向。