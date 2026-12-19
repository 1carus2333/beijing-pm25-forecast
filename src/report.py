from analysis import *
import base64
def charts(*ids):
    return '<div>'+''.join('<img alt="图'+str(i)+'" src="data:image/png;base64,'+base64.b64encode((o/f'{i}.png').read_bytes()).decode()+'">' for i in ids)+'</div>'
def table(df):
    return df.rename(columns=dict(h='提前小时',model='方法',gain='MAE 降幅 (%)',bias='平均偏差',n='样本数',level='浓度区间')).round(3).to_html(index=False)
html=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><title>北京单点 PM2.5 浓度预测</title>
<style>body{{max-width:1040px;margin:4% auto;padding:0 3%;font:17px/1.8 'Microsoft YaHei',sans-serif;color:#19354a}}h2,a{{color:#08697b}}h2{{margin-top:2em;border-top:1px solid #cbdade;padding-top:1em}}div{{display:flex;flex-wrap:wrap}}img{{width:50%;object-fit:contain}}table{{border-collapse:collapse;width:100%;font-size:90%}}th,td{{padding:5px;border:0;text-align:right}}th{{background:#11596a;color:white}}tr:nth-child(even){{background:#edf5f6}}aside{{background:#eef6f5;padding:18px}}@media(max-width:740px){{img{{width:100%}}table{{font-size:11px}}}}@media print{{h2{{break-after:avoid}}table,img{{break-inside:avoid}}}}</style>
<small>机器学习课程项目　/　北京　2010—2014</small>
<h1>历史浓度与气象信息能提前多久预测 PM2.5？</h1>
<aside>在北京单个监测点的 2014 年测试中，LSTM 在四种跨度上的平均绝对误差均最低。提前 1 小时时，相比直接沿用当前浓度，误差降低 6.38%。提前 12 小时的相对降幅扩大至 14.75%，但绝对误差已从 11.16 升至 45.78 μg/m³。高浓度时段仍有明显低估。</aside>
<h2>01　数据与时间规律</h2>
<p>UCI 数据含 43,824 个连续小时，时间戳无重复。美国驻北京大使馆监测点的浓度缺失 2,067 次（4.72%），首都机场气象字段完整。两地位置不同，结果仅描述该监测点和历史时期。每个预测跨度均要求当前与目标浓度有效，先保留完整时间轴构造特征，再筛选样本。缺测时段的预测能力未纳入评价。</p>
<p>以下六图仅使用训练期。浓度均值 97.82 高于中位数 73，分布右偏。相邻小时相关系数达 0.961，说明沿用上一小时实测值是有竞争力的基准。西北风编码 NW 下的平均浓度约 67.39，东南风 SE 下约 113.44。季节等因素也可能造成差异，不能据此推断因果关系。</p>
{charts(1,2,3,4,5,6)}
<h2>02　怎样模拟逐小时预测</h2>
<p>假设截至当前小时的观测可用，分别直接预测 1、3、6、12 小时后的浓度。按目标时间划分，2010—2012 年训练，2013 年按 MAE 选参数，2014 年测试。一步任务依次有 24,274、8,643、8,626 条记录。测试期间使用已到达的真实观测，模型权重保持固定。</p>
<p>Base 沿用当前浓度。岭回归 Ridge 在 1、10、100 中选择正则强度，随机森林 RF 使用 200 棵树并比较深度 12 与不限深度。XGB 使用 250 棵提升树，学习率 0.05，比较深度 3 和 6。表格模型使用目标日历、当前气象、当前与历史浓度、3/6/24 小时滚动统计。岭回归与森林按训练中位数补缺，XGB 使用原生缺失处理。</p>
<p>LSTM 读取过去 24 小时的浓度、气象、周期编码和缺失标记。历史浓度向前填充，开头空缺用训练中位数补齐，按训练统计量标准化。两层各 64 单元，Dropout 0.2，Adam 学习率 0.001，批量 128，最多 50 轮，验证误差连续 8 轮未改善即停止。四个跨度依次选中第 12、12、7、2 轮。各模型输入窗口不同，比较反映整套预测方案的表现。</p>
{charts(7,8)}
<h2>03　独立测试结果</h2>
<p>MAE 衡量平均绝对误差，RMSE 对大误差更敏感，平均偏差为预测减实测，三者单位均为 μg/m³。R² 衡量相对于使用实测均值的拟合改善。降幅以相同跨度的 Base 为参照。</p>
{table(main)}
{charts(9,11)}
<p>提前一小时，随机森林在表格模型中 MAE 最低，岭回归的 RMSE 更低。LSTM 较基准平均少错 0.76 μg/m³。不同跨度的有效时刻略有差异，跨度间比较仅反映总体趋势。</p>
<h2>04　气象信息增加了多少预测价值？</h2>
<p>固定 XGBoost 算法，A 使用日历和气象，B 使用日历和历史浓度，XGB 使用全部特征，各自按验证集选深度。加入气象后，B 的 MAE 从 11.953 降至 11.784，改善约 1.41%。只使用 A 时误差升至 45.137，近期浓度提供了主要信息。</p>
{table(r[(r.h==1)&r.model.isin(['A','B','XGB'])])}
{charts(10,13,14)}
<p>从测试集每五条抽一条，使用 TreeSHAP 分解一步 XGB 原始输出。当前浓度 pm_lag_0 平均绝对贡献 67.85，累计风速 Iws 为 2.77。红色表示较高特征值，横轴正值表示推高预测。特征相关性会影响贡献分配，贡献大小不能直接解释为移除特征后的误差变化。</p>
<h2>05　高浓度与突变时段</h2>
{table(g[g.model.isin(['Base','LSTM'])])}
{charts(12)}
<p>按实测浓度分组，区间仅用于误差诊断。达到 150 的 1,753 个小时中，LSTM 的 MAE 从基准的 20.74 降至 19.86，但偏差由 −3.88 变为 −8.91。总体精度提高的同时，高值低估更明显。按实测值分组也会放大这种向均值回归的现象。</p>
<p>4 月 9 日 20 时，实测浓度从上一小时的 80 跳至 580，LSTM 预测 89.69。这是其一步绝对误差最大的一次。单点记录不足以区分真实突变和观测异常，评价保留该点。进一步研究可结合邻站记录核查，并在其他年份重复验证。本次只使用一个测试年和一次随机初始化，不能据此断定某类网络普遍占优。</p>
<footer>Chen, S. (2015). <a href="https://doi.org/10.24432/C5JS49">Beijing PM2.5</a>. UCI Machine Learning Repository. CC BY 4.0。本文对原数据进行了筛选、特征构造和统计分析。</footer></html>"""
(ROOT/'docs'/'report.html').write_text(html,encoding='utf8')
