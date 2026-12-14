---
title: "模型还在写，客户端为什么像断线了？"
highlight: true
description: "SGLang Qwen4 的工具参数何时可见、何时可执行，用同一段输出来做对照。"
---

在一次流式 `write_file` 请求里，服务已经开始生成，客户端却直到 **19.1 秒**才看到第一个 `tool_calls` 事件。报告称这一包带了 **2,425 个参数字符**。这是 [SGLang #55434](https://github.com/sgl-project/sglang/issues/55434) 在 DGX Spark 上用 Qwen4-35B-A3B BF16、day-zero 容器得到的个例。复现脚本只打印带 `tool_calls` 的事件；19.1 秒从发起请求算，不能读成网络 19 秒没动，更不是 parser 吃了 19 秒 CPU。

## 数据在哪儿等？

看 [合入 main 的 Qwen4 detector](https://github.com/sgl-project/sglang/blob/234d7324dd2136e4ec061e98d3a912608063fcd6/python/sglang/srt/function_call/qwen4_detector.py#L817-L905)。块外的普通文本可以随到随发。扫到工具调用后，`_CallScanner` 把正文片段攒在 `_parts`，只把可能跨包的结束标记留在 `_held`。闭合行到齐，才拼出完整块，交给后面的解析与序列化。**识别结束标记已经是增量的；不是每来一包就把历史参数重新解析一遍。** 参数晚出现，主要是这条路径选择等整个调用闭合才交付。[#55676](https://github.com/sgl-project/sglang/pull/55676) 合入的是这条路径，不是下面的参数早发补丁。

## 分享进度，不提前执行

只要 schema 确定某个参数是字符串，就可以把已确定属于值的字符转义成 JSON 片段，先让界面显示进度。遇到可能是闭合行的包尾，暂时扣住；联合类型等需要看到后文才能定型的值，仍要等参数闭合。客户端收到半段参数不等于拿到了可执行的调用。

截至 12 月 14 日，[#55449](https://github.com/sgl-project/sglang/pull/55449) 还在审，目标是 `qwen4` 集成分支，不是已经发布的 SGLang。候选版在字符串值开始且有可发文本时，或某个参数闭合时，才告知客户端函数名；不会在只看到函数头时就宣布一个可能过早截断的调用。[固定版本的测试](https://github.com/1159741258/sglang/blob/979897ea347eb249681275d82fa20b3a5071e904/test/registered/unit/function_call/test_qwen4_detector.py#L960-L1161)覆盖了字符串提前发、半截标签不泄入正文、已发出的索引不被后续调用复用等情况。这里核对的是实现和测试用例，不报告线上速度或把候选当成稳定版。

## Talk with Code：只换发布策略

固定同一段模型输出，假设函数头已经确认，且只有一个字符串参数。唯一变量是「字符串片段是否先发」。下面是可用 Node 运行的离线小模型，不是通用 XML parser 或真实 SSE 服务。

```js
const END = "\n</parameter>\n</function>\n</tool_call>";
function replay(chunks, early) {
  let pending = "", body = "", escaped = "", first = null;
  const quote = s => JSON.stringify(s).slice(1, -1);
  for (const [tick, chunk] of chunks.entries()) {
    pending += chunk;
    const end = pending.indexOf(END);
    let n = end >= 0 ? end : pending.length;
    if (end < 0) {
      let k = Math.min(n, END.length - 1);
      while (k && !END.startsWith(pending.slice(-k))) k--;
      n -= k;
    }
    const safe = pending.slice(0, n);
    pending = pending.slice(n);
    body += safe;
    if (early && safe) {
      first ??= tick;
      escaped += quote(safe);
    }
    if (end >= 0) return {
      first: first ?? tick, ready: tick,
      args: early ? '{"content":"' + escaped + '"}' : JSON.stringify({content:body})
    };
  }
  return {first, ready:null, args:null};
}

const chunks = [
  "print(\"hello\")\n",
  "path = \"a\\\\b\"",
  "\n</parameter>\n</function>\n</tool_",
  "call>"
];
const whole = replay(chunks, false);
const stream = replay(chunks, true);
const cut = replay(chunks.slice(0, -1), true);
console.assert(whole.args === stream.args);
console.assert(whole.first === 3 && stream.first === 0);
console.assert(whole.ready === 3 && stream.ready === 3);
console.assert(cut.ready === null);
```

合成回放显示：第一段参数从第 **3** 个 tick 提前到第 **0** 个，完整调用仍在第 **3** 个 tick；去掉最后一包，早发组虽有预览，仍没有可执行调用。以上是输入分片的事件序号，不是时间。代码里的 `ready` 只代表这个窄模型的闭合；实际工具执行还要核对服务完成状态和 schema。测试不声称覆盖真实 tokenizer、任意 Unicode 边界或完整错误修复语义。

## 下一次测什么？

[GhostShell](https://arxiv.org/abs/2508.05298) 关注流式解析与执行编排，[RealtimeTool](https://proceedings.mlr.press/v306/shi26w.html) 从调用表示与解码入手。这里更窄：固定模型输出和客户端协议，分别记**首个参数事件、完整调用、最长无参数间隔，以及 parser CPU 时间**。短请求和长字符串请求混跑，就能多回答一个问题：大调用的进度更早了，是否以同一服务里短请求的尾延迟为代价？没有这样的对照，别把「早看到」写成「解析更快」。
