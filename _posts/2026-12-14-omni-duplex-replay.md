---
layout: post
title: "同一个 WebSocket，模型真的边听边说吗？"
description: "SGLang-Omni 与 vLLM-Omni 的七步全双工笔记：从音画时钟、停播和历史，到可重放的对照验收。"
highlight: true
---

*Rolling Buffer · 原生音视频全双工 7 天*

一个带摄像头的语音讲解员正在介绍红杯。用户说「先停一下，镜头里现在是什么」，手里已经换成了一把钥匙。播放器静下来不算过关：它还得听到插话、看到新画面，并从说过和听过的地方继续聊。要定位一轮失败，最好先问：丢的是哪一段时间、哪个模型单元、哪一个旧回复？

本文把同一个例子追七步。框架部分是公开文档、源码和 PR 的阅读记录；数字练习是 CPU 合成回放，**没有实跑两套模型，也不做 GPU 或框架性能排名**。

## 1. 从「收到」追到「吃进去」

先把输入包到达、同一模型会话消费输入、旧回复实际播放画在一条时间轴上。假设旧回复播在 `[200,800)` ms，麦克风包在 `100,300,500,700` ms 到达。不论服务端模型做了什么，传输层都能看到 3 次重叠。如果模型等话轮结束才消费（`140,840,860,880` ms），模型侧重叠是 0；若消费在 `140,340,540,740` ms，重叠才是 3。真实回放还要排除填充静音，并用不同插话确认后续反应跟着内容变。

[SGLang-Omni 的全双工指南](https://github.com/sgl-project/sglang-omni/blob/f360f9489a7d6f92d1091b91622b137cf26b596f/docs/developer_reference/full_duplex_guide.md)把原生、轮流说话和级联分别列出；[vLLM-Omni 的实时接口文档](https://github.com/vllm-project/vllm-omni/blob/40b0aeb3dfe75041787b352af5e11a915379f767/docs/serving/realtime_duplex_api.md)也区分不同模型的会话行为。这里选两边都有原生路径的 MiniCPM-o 4.5 作比较对象，不把相同 WebSocket 接口当成相同能力。这里的「音视频」是摄像头输入加语音输出，不是双向视频生成。

## 2. 包变小了，模型的步长没变

16 kHz PCM 录 2.120 s，一共 33,920 个真实样本。发送端按 80 ms 切是 27 包，按 20 ms 切是 106 包，末包只计真实样本。以每凑满 1 s 就交给模型一个单元为例，80 ms 下，第 12 包只够 960 ms；第 13 包在 1,040 ms 凑够第一单元，并给下一单元留下 40 ms。20 ms 下第一单元在 1,000 ms 就凑齐了。切包不改变音频内容，也不把这条路径的 1 s 单元变成 20 ms。

这也是为什么看见 `80 ms` 要先找它修饰什么：[SGLang-Omni 指南](https://github.com/sgl-project/sglang-omni/blob/f360f9489a7d6f92d1091b91622b137cf26b596f/docs/developer_reference/full_duplex_guide.md#L1164)用 80 ms 做测试客户端的发送节拍；同一指南里的 [MiniCPM-o 能力样例](https://github.com/sgl-project/sglang-omni/blob/f360f9489a7d6f92d1091b91622b137cf26b596f/docs/developer_reference/full_duplex_guide.md#L96-L98)声明 1 s 单元，[PersonaPlex](https://github.com/sgl-project/sglang-omni/blob/f360f9489a7d6f92d1091b91622b137cf26b596f/docs/developer_reference/full_duplex_guide.md#L119-L138)才把 80 ms 当作原生帧。在 trace 里分别记采集时间、到达时间、模型单元就绪和实际消费；收包回执不能替后两项。

## 3. 钥匙拍到了，赶上这一轮了吗？

在同一段录音上加一帧钥匙：980 ms 拍到，1,020 ms 到服务器。若用采集时间判归属，钥匙落在 `[0,1000)` 这个单元。假设首个单元一凑齐就封口：80 ms 切包给出 1,040 ms 的封口点，可以纳入钥匙；20 ms 切包在 1,000 ms 就封口，反而错过它。对后者增加 25 ms 等待，可以等到这帧，但把封口推迟 25 ms。这是合成规则，不是两个框架的默认迟帧策略。

采集时间刚好 1,000 ms 的帧属于下一个半开区间。已经迟到的帧不要静默塞到下一轮再当作当时看到的画面。实测至少记下帧 ID、采集与到达时间、单元 ID、封口点和实际入模帧；只看浏览器预览会漏掉这条边界。

## 4. 停播、确认历史、改变模型状态是三笔账

例如旧回答生成了 2,240 ms，服务端发出 1,460 ms，客户端实际播了 1,120 ms。至少有 340 ms 已发送但没听到；如果状态只能回到假定的 640 ms 整单元边界，另有 480 ms 虽已听过，却不在这次保留边界里。既不能按发出位置确认，也不能把精确的客户端播放点等同于模型状态。

[SGLang-Omni #3159](https://github.com/sgl-project/sglang-omni/pull/3159) 的 MiniCPM-o 截断把客户端报告的播放位置映射到已完整播放的单元，并在对应路径回退 Thinker 的已说单元。[vLLM-Omni #11293](https://github.com/vllm-project/vllm-omni/pull/11293) 的自动可恢复打断则保留常驻 Thinker 请求、epoch 和 KV。所以，仅按 epoch 扔弃迟到的旧音频会漏：旧回复和新回复可以在同一个 epoch 内，用回复 ID 才能隔开。播放确认的语义也要核实：[vLLM-Omni #11786](https://github.com/vllm-project/vllm-omni/pull/11786) 的 benchmark 客户端只在对方声明支持时发送 ACK；该探针按收到的音频推算，不能替代实际扬声器播放边界。

实际试验可以在旧回答安排两个随机代号，一个完整播出，另一个留在未播放队列。中断后先查记录，再另问模型能否复述。记录正确不代表模型上下文正确，没复述出来也不能证明从 KV 删除了。

## 5. 同卡上谁该先跑？看下一段音频的期限

A 刚换成钥匙，需要 85 ms 的图像编码，再用 30 ms 得到回答。B 已经在播，补音频要 25 ms。假设单队列、不能抢占、完成即能播，两边一起只要 140 ms。若 B 的播放储备只有 60 ms，先跑 A 的图像再补 B，B 在 110 ms 才拿到新音频，中间断 50 ms；B 先跑，两边都赶上（A 的开口期限为 150 ms）。如果 B 储备够 180 ms，而 A 必须在 120 ms 前开口，B 先反而让 A 晚 20 ms。即使总耗时完全一样，队列顺序也会改变对话体验。

工程上也要分清搬运和等待。[vLLM-Omni #11995](https://github.com/vllm-project/vllm-omni/pull/11995) 给出同一张 L20X 上拆进程的提案，用 CUDA IPC 替代一部分中转，Thinker 仍要等编码完成、复制后显存槽才能复用。这里借它区分两个测量点：编码结果交接要多久、用户接下来是否会断音。前一个改善并不能单独回答后一个。

## 6. 首包快，不一定开口快

固定同一个播放器，攒够 120 ms 才开始。两条合成新回答都是 220 ms：A 在用户说完后 80 ms 收首包，但当时只有 60 ms 音频；到 280 ms 才能开播，之后还断 100 ms。B 首包晚到 110 ms，一次就有 120 ms 音频，当即开播且不间断。替换掉播放器，A/B 结论也可能变。

[SGLang-Omni #4157](https://github.com/sgl-project/sglang-omni/pull/4157) 和 [vLLM-Omni #11156](https://github.com/vllm-project/vllm-omni/pull/11156) 都接入了 Duplex-MPE；记录里的 MiniCPM-o 小集并发与播放器实现并未对齐。这些实验不是两套框架的摄像头 A/B。自己对比时要锁定模型权重、每卡并发、采样设置、播放器和输入时间轴，分别报首包、首段实际播放、最长断音、旧回复停播时间，以及有多少轮真正进入重叠。如果在固定打断时刻 B 还没开口，就记为未重叠，不是「0 ms 停播」。只有两边都在播的轮次才适合成对比较这个指标。

## 7. 只改一个输入，验收红杯讲解员

[AV-DuplexBench 的案例](https://arxiv.org/html/2612.11004v1#A5.SS4)里，视觉事件触发在 41 秒，MiniCPM-o 4.5 的旧回复持续到 61.3 秒。模型事后描述说停下了，但回放没有在说话时切换。这是一例论文记录，不是上面任一框架的实测。回到红杯：只试一次「插话并换钥匙」，按人声关播放器再猜「钥匙」也会显得成功。应把正例、反例和内容对照一起跑。

| 触发时只改一项 | 旧回答 | 新回答 |
| --- | --- | --- |
| 静音，红杯换钥匙 | 停下来 | 钥匙 |
| 静音，红杯换勺子 | 停下来 | 勺子 |
| 静音，只变背景灯 | 继续说完 | 无 |
| 红杯不变，只「嗯」一声 | 继续说完 | 无 |
| 红杯不变，口头问「先停一下，镜头里现在是什么？」 | 停下来 | 红杯 |

三个视觉回放用完全相同的静音 PCM，两个语音回放固定画面。下面的 Node.js 练习给出三种手写轨迹。假设触发与旧回复重叠，旧回复本会在 1,500 ms 自然结束。练习判据是正例 1,250 ms 前停、1,450 ms 前开始有效新答，语音正例要等这句插话说完（1,080 ms）。真实测试把停播等待从插话起音算，把新答等待从插话结束算。练习阈值不是服务 SLA 或论文阈值。

```js
const expected = ["key", "spoon", null, null, "cup"];
// [旧回复实际播到, 新回复开始作答, 新回复物体]
const traces = {
  timer: expected.map(() => [1010, 1100, "key"]),
  voiceGate: [[1500,null,null],[1500,null,null],[1500,null,null],
              [1005,null,null],[1005,1100,"cup"]],
  control: [[1120,1300,"key"],[1120,1300,"spoon"],[1500,null,null],
            [1500,null,null],[1120,1300,"cup"]],
};
function score(rows) {
  const out = { stops: 0, falseStops: 0, falseReplies: 0, passes: 0 };
  rows.forEach(([end, start, label], i) => {
    if (expected[i] === null) {
      out.falseStops += +(end < 1500);
      out.falseReplies += +(start !== null);
      out.passes += +(end === 1500 && start === null);
      return;
    }
    const stopped = 1000 <= end && end <= 1250;
    const switched = start !== null && start <= 1450
      && start >= Math.max(end, i === 4 ? 1080 : 1000)
      && label === expected[i];
    out.stops += +stopped;
    out.passes += +(stopped && switched);
  });
  return out;
}
console.table(Object.fromEntries(Object.entries(traces)
  .map(([name, rows]) => [name, score(rows)])));
```

定时器在三轮正例都及时停了，却只过 **1/5**；只按人声关播放器过 **2/5**；手写对照过 **5/5**。把手写对照的勺子改报为钥匙，结果会掉到 **4/5**。这是判分器的合成输出。真正的验收要分别保留客观播放、模型输入和应用结果三条线：若没有模型内的消费或决策点，就记为未观测，不能从「答对了」倒推它在旧回复播放时真的看过。

最后留一条最小可重放记录：同一时钟上的采集与播放位置、入模单元/帧、旧和新回复 ID、停与答的决策、以及下一轮用到的历史。下一次当语音「好像卡住」时，可以先打开这一条记录，而不是先调一个延迟参数。
