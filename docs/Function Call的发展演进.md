# Function Call的发展演进

BaymaxBot 形象分析                                                                                                                                                                                                                                                                                  开箱即用的多通道 AI 助手」 - 一个实用主义导向的个人智能助手，名字灵感来自《超能陆战队》中的大白(Baymax)，暗示其温和、可靠、服务型的特质。                                                                                                                                                               理想人格化描述
BaymaxBot 是一位安静高效的个人管家。它不喧哗，但总在你需要时出现；它记得你的偏好，学习你的习惯；它可以在命令行、网页、手机任何地方与你对话；它是数字时代的「大白」——温和、可靠、随时待命。视觉联想，颜色: 医疗白 + 科技蓝（参考 Baymax 原型）形状: 圆润、亲和、无攻击性；交互: 简洁直接，不过度设计



function call是由诸多专家共同参与实现的，并非哪一个所发现或发明的。

ReAct实现工具调用

1. 先跑通 **ReAct 的 Prompt 模板**（最简单上手）
2. 再参考 **Toolformer 的数据构造方法**（提升模型自主性）
3. 最后结合 **Gorilla 的 API 微调策略**（提升调用准确率）

###### Toolformer: Language Models Can Teach Themselves to Use Tools

* https://arxiv.org/abs/2302.04761