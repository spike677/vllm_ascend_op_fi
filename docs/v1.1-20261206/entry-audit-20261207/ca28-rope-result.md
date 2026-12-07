# ca28 RoPE 实测与独立复核

两项、各16组4/8-token请求通过。故障/恢复答案及完整logits与c22逐位一致，双rank每层applied=consumed、failed=0，clean及审计归零。窗口957.16秒，已关闭。

累计故障恢复通过40/65；该次部署允许40/65、绑定17/38。不是资格登记。C14 MLA及C15 KV前置依赖仍unknown。

原件包SHA256：6d1f38093a1e54678cc0b33cdf9f102a6dca280ce6cfdc8d6ebe47c999136b2c。
原始tokenize响应SHA：0f94b041fd3cc4240568c9891e626c8bdec62963a160beb68782817ff999c551。
归档响应经控制器JSON缩进重写，SHA不同；独立审查同时验证原始SHA、封存SHA和内容逐项相等，4659个真实token未变。只修审查工具，不修改原件或产品。

附带只读随机采样结果与c22一致，证明存在random_sample之前的温度div_。ca31观察器只在实际random_sample内记录目标div/exp/argmax；CPU新增此前置div_回归，无设备487/487通过。采样契约仍待A2验证。
