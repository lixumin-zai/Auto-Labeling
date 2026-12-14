from pathlib import Path
from html import escape

ROOT = Path(__file__).parent
INK = '#17243b'
MUTED = '#65758b'
BLUE = '#356be8'
TEAL = '#078a79'
ORANGE = '#da7806'
RED = '#cd4654'
PURPLE = '#8057d5'
PARTS = []


def text(horizontal, vertical, value, size=21, color=INK, weight=400):
    PARTS.append(f'<text x="{horizontal}" y="{vertical}" font-family="PingFang SC, Noto Sans SC, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(value)}</text>')


def rect(horizontal, vertical, width, height, stroke='#d7e0ed', fill='white', radius=10, dashed=False, opacity=None):
    dash = ' stroke-dasharray="8 6"' if dashed else ''
    alpha = f' fill-opacity="{opacity}"' if opacity is not None else ''
    PARTS.append(f'<rect x="{horizontal}" y="{vertical}" width="{width}" height="{height}" rx="{radius}" stroke="{stroke}" stroke-width="2" fill="{fill}"{dash}{alpha}/>')


def line(start_x, start_y, end_x, end_y, color='#dce4ee', width=2, dashed=False):
    dash = ' stroke-dasharray="6 5"' if dashed else ''
    PARTS.append(f'<line x1="{start_x}" y1="{start_y}" x2="{end_x}" y2="{end_y}" stroke="{color}" stroke-width="{width}"{dash}/>')


def arrow(start_x, start_y, end_x, end_y, color=TEAL):
    line(start_x, start_y, end_x, end_y, color, 3)
    direction = 1 if end_x >= start_x else -1
    PARTS.append(f'<path d="M {end_x-direction*10} {end_y-6} L {end_x} {end_y} L {end_x-direction*10} {end_y+6}" stroke="{color}" stroke-width="3" fill="none"/>')


def page(horizontal, vertical, width=440, height=315):
    PARTS.append(f'<path d="M {horizontal} {vertical} H {horizontal+width-22} L {horizontal+width} {vertical+22} V {vertical+height} H {horizontal} Z" fill="#ffffff" stroke="#cbd6e6" stroke-width="2"/>')
    line(horizontal+width-22, vertical, horizontal+width-22, vertical+22)
    line(horizontal+width-22, vertical+22, horizontal+width, vertical+22)


def region(horizontal, vertical, width, height, label, color=BLUE, dashed=False):
    rect(horizontal, vertical, width, height, color, color, 0, dashed, .07)
    tag_width = min(width, max(52, len(label)*18+12))
    rect(horizontal, vertical, tag_width, 26, color, color, 0)
    text(horizontal+5, vertical+20, label, 17, 'white', 600)


def body(horizontal, vertical, lines, size=20):
    for index, value in enumerate(lines):
        text(horizontal, vertical+index*31, value, size)


def begin(number, title, subtitle, height):
    PARTS.clear()
    PARTS.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{height}" viewBox="0 0 1160 {height}">')
    rect(0, 0, 1160, height, '#eff3f8', '#f6f8fc', 18)
    rect(30, 28, 43, 34, INK, INK, 8)
    text(40, 52, f'{number:02}', 21, 'white', 600)
    text(87, 54, title, 29, INK, 600)
    text(30, 92, subtitle, 19, MUTED)


def panel(horizontal, vertical, width, height, title, color=MUTED):
    rect(horizontal, vertical, width, height)
    text(horizontal+18, vertical+33, title, 22, color, 600)


def save(name):
    PARTS.append('</svg>')
    (ROOT / name).write_text('\n'.join(PARTS))


begin(1, '边界：内容完整，空白少带', '框住题号、题干、选项及必要图表；留少量余量，避开栏目和邻题。', 630)
for horizontal, title, color in [(30, '易错：把标题、答题空白和下一题一起框入', RED), (595, '正确：贴合第 1 题的可见内容', TEAL)]:
    panel(horizontal, 116, 535, 475, title, color)
    page(horizontal+36, 168, 460, 335)
    text(horizontal+58, 206, '一、选择题（每题 3 分）', 19, MUTED)
    line(horizontal+56, 220, horizontal+475, 220)
    body(horizontal+67, 281, ['1. 下列计算结果正确的是（   ）', '   A. 2 + 3 = 5       B. 2 × 3 = 5', '   C. 6 ÷ 2 = 2       D. 5 − 2 = 1'])
    text(horizontal+68, 387, '答题留白', 19, MUTED)
    text(horizontal+67, 450, '2. 如图，求三角形的面积。', 20)
    region(horizontal+49, 182 if color==RED else 231, 435, 300 if color==RED else 115, '第1题', RED if color==RED else BLUE)
    text(horizontal+20, 547, '标题与空白不是题目内容；下一题必须独立。' if color==RED else '完整保留选项最后一行，少留边，不切笔画。', 20, color)
save('01-boundaries.svg')

begin(2, '拆分：可独立作答的小题，要保留独立身份', '题干、小题和解题步骤是三种不同内容。不要只因出现序号就拆题。', 645)
panel(30, 116, 535, 480, '需要拆：公共题干 + 两个独立设问', TEAL)
page(62, 171, 469, 342)
body(85, 232, ['2. 已知长方形的长为 9 厘米，', '   宽为 6 厘米，回答下列问题。'])
region(77, 185, 430, 88, 'Q2 题干')
text(90, 338, '（1）求长方形的周长。', 22)
region(77, 289, 430, 65, 'Q2(1)', TEAL)
text(90, 429, '（2）求长方形的面积。', 22)
region(77, 380, 430, 65, 'Q2(2)', PURPLE)
text(48, 552, '两道小题都关联 Q2；题干只框一次。', 21, TEAL)
panel(595, 116, 535, 480, '保持一题：题内列举、步骤和作答空格', INK)
page(627, 171, 469, 342)
body(652, 240, ['3. 按下列步骤测量一片树叶的面积。', '① 在方格纸上描出轮廓。', '② 数出完整方格。', '③ 估算剩余部分，写出面积。'], 20)
region(642, 190, 430, 243, 'Q3')
text(653, 407, '结果：________ 平方厘米。', 21)
text(613, 552, '只有一个作答目标；步骤不自动变成小题。', 21, INK)
save('02-subquestions.svg')

begin(3, '续接：看内容是否接得上，再判断是否同一题', '同一道题可以有多个框。相同颜色和编号表示同题，不表示跨页画一个大框。', 690)
panel(30, 116, 535, 527, '同页跨栏：左栏末尾 → 右栏顶部', TEAL)
page(63, 172, 468, 332)
line(298, 190, 298, 480, '#cbd6e6', 2, True)
text(90, 205, '左栏', 18, MUTED)
text(324, 205, '右栏', 18, MUTED)
body(82, 398, ['8. 如图，已知', 'AB ∥ CD，求…'], 20)
region(77, 349, 199, 91, 'Q8-1')
body(320, 270, ['…∠ABC 的度数。', '请写出解题过程。'], 20)
region(313, 222, 199, 93, 'Q8-2')
PARTS.append('<path d="M 272 445 C 345 485 282 325 318 322" fill="none" stroke="#356be8" stroke-width="3" stroke-dasharray="7 5"/>')
text(48, 548, '按阅读顺序连接：Q8-1 → Q8-2。', 21, TEAL)
text(48, 581, '跨栏正文和分离配图分别框，保留同题归属。', 20, MUTED)
panel(595, 116, 535, 527, '跨页：连续则续接；缺页则标残缺', TEAL)
page(629, 188, 208, 304)
page(881, 188, 208, 304)
text(653, 226, '印刷第 6 页', 19, MUTED)
text(905, 226, '印刷第 7 页', 19, MUTED)
region(644, 371, 177, 85, 'Q8-1')
text(653, 421, '题干未结束…', 18)
region(897, 242, 177, 85, 'Q8-2')
text(905, 292, '…续接上一页', 18)
arrow(827, 350, 888, 350, BLUE)
text(613, 548, '页码连续 + 首尾内容吻合：绑定同一题。', 20, TEAL)
text(613, 581, '若第 7 页缺失：第 6 页缺尾，后页缺头。', 20, RED)
save('03-continuations.svg')

begin(4, '归属：公共材料只框一次，配图必须找对题', '谁使用材料，就建立谁的引用；图片位置近，不等于属于相邻题。', 685)
panel(30, 116, 535, 521, '一材多题：材料与两道题各自成框', TEAL)
page(65, 174, 465, 352)
region(81, 189, 430, 103, 'M1 公共材料', PURPLE, True)
body(96, 238, ['阅读下列实验记录，完成 6—7 题。', '温度升高后，测得气体体积发生变化。'], 19)
region(81, 320, 195, 88, 'Q6')
text(96, 375, '6. 判断变化趋势。', 18)
region(314, 320, 197, 88, 'Q7', TEAL)
text(326, 375, '7. 解释变化原因。', 18)
arrow(175, 315, 175, 299, PURPLE)
arrow(408, 315, 408, 299, PURPLE)
text(48, 569, 'M1 只标一份；Q6、Q7 分别引用它。', 21, TEAL)
text(48, 604, '共用图表、阅读短文、完形材料同样处理。', 20, MUTED)
panel(595, 116, 535, 521, '并排图带：按图题和内容分别归属', TEAL)
page(630, 174, 465, 352)
text(653, 230, '23. 比较两电路中灯泡的亮度。', 20)
region(645, 184, 430, 57, 'Q23 正文')
region(645, 270, 202, 151, 'Q23-2 图')
region(873, 270, 202, 151, 'Q24-1 图', TEAL)
for horizontal in (674, 901):
    PARTS.append(f'<path d="M {horizontal} 330 H {horizontal+130} V 365 H {horizontal} Z" stroke="#43546c" stroke-width="2" fill="none"/>')
    PARTS.append(f'<circle cx="{horizontal+65}" cy="330" r="15" fill="white" stroke="#43546c" stroke-width="2"/>')
text(682, 401, '（第23题图）', 18)
text(908, 401, '（第24题图）', 18)
text(653, 488, '24. 根据右图判断开关的状态。', 20)
region(645, 440, 430, 61, 'Q24-2 正文', TEAL)
text(613, 569, '两张图不能被一个题框一起吞入。', 21, TEAL)
text(613, 604, '细粒度分框；总览合框也要避开邻题。', 20, MUTED)
save('04-materials-figures.svg')

begin(5, '包含框：先分清“同题补全”还是“误合多题”', '虚线蓝框：先前候选。实线橙框：后来的大框。候选框不等于最终答案。', 855)
for top, title, single in [(120, '场景 A｜一对一：同题小框被后续完整框覆盖', True), (475, '场景 B｜一对多：一个粗框罩住两道独立题', False)]:
    text(32, top+18, title, 24, INK, 600)
    for index, label in enumerate(['候选框', '易错结果', '推荐结果']):
        horizontal = 30+index*378
        panel(horizontal, top+35, 344, 262, label, MUTED if index==0 else RED if index==1 else TEAL)
        page(horizontal+40, top+80, 265, 184)
        if single:
            body(horizontal+65, top+148, ['12. 已知三角形 ABC，', '求 ∠A 的度数。', '请说明理由。'], 19)
            if index == 0:
                region(horizontal+52, top+92, 236, 151, '完整候选', ORANGE)
                region(horizontal+60, top+104, 213, 48, '小候选', BLUE, True)
            elif index == 1:
                region(horizontal+52, top+92, 236, 151, 'Q12', BLUE)
                region(horizontal+60, top+104, 213, 48, '重复 Q12', RED)
            else:
                region(horizontal+52, top+92, 236, 151, 'Q12 一题一份', BLUE)
        else:
            text(horizontal+62, top+144, '23. 计算右式的结果。', 19)
            text(horizontal+62, top+229, '24. 判断下列说法。', 19)
            if index == 0:
                region(horizontal+51, top+90, 241, 156, '粗候选', ORANGE)
                region(horizontal+59, top+98, 220, 54, 'Q23', BLUE, True)
                region(horizontal+59, top+183, 220, 54, 'Q24', TEAL, True)
            elif index == 1:
                region(horizontal+51, top+90, 241, 156, '误合成一道题', RED)
            else:
                region(horizontal+59, top+98, 220, 54, 'Q23', BLUE)
                region(horizontal+59, top+183, 220, 54, 'Q24', TEAL)
    text(38, top+328, '同一题且内容更完整：保留完整框，删除重复小框，不新增题号。' if single else '粗框跨越两个题号：保留两道独立题，舍弃巨框，题目数保持为 2。', 21, TEAL)
save('05-containment.svg')

begin(6, '更新候选：覆盖不完整先保留，已确认题不要被改写', '是否替换取决于题目内容与归属；相交面积大，也可能是不同题。', 875)
for top, title, partial in [(117, '场景 C｜偏松框只覆盖部分内容：不要用它替换原题', True), (479, '场景 D｜新候选覆盖旧题 + 新题：保留旧题，核对新增部分', False)]:
    text(32, top+18, title, 23, INK, 600)
    for index, label in enumerate(['候选框', '易错结果', '推荐结果']):
        horizontal=30+index*378
        panel(horizontal, top+35, 344, 272, label, MUTED if index==0 else RED if index==1 else TEAL)
        page(horizontal+40, top+80, 265, 194)
        text(horizontal+64, top+145, '23. 已知条件与设问。', 19)
        text(horizontal+64, top+231, '24. 下一道题的内容。', 19)
        if partial:
            if index==0:
                region(horizontal+51, top+92, 239, 139, '偏松候选', ORANGE)
                region(horizontal+58, top+99, 222, 48, 'Q23', BLUE, True)
                region(horizontal+58, top+185, 222, 60, 'Q24', TEAL, True)
            elif index==1:
                region(horizontal+51, top+92, 239, 139, '截断 / 误并', RED)
            else:
                region(horizontal+58, top+99, 222, 48, 'Q23', BLUE)
                region(horizontal+58, top+185, 222, 60, 'Q24', TEAL)
        else:
            if index==0:
                region(horizontal+51, top+92, 239, 155, '新候选', ORANGE)
                region(horizontal+58, top+99, 222, 48, 'Q23 已确认', BLUE)
            elif index==1:
                region(horizontal+51, top+92, 239, 155, '重复包含 Q23', RED)
            else:
                region(horizontal+58, top+99, 222, 48, 'Q23 不变', BLUE)
                region(horizontal+58, top+185, 222, 60, 'Q24 新增', TEAL)
    text(38, top+340, '原来的两道题内容独立且完整，偏松候选不能同时替换它们。' if partial else '新增部分确为新题才新增；若是 Q23 的续段，仍归 Q23。', 21, TEAL)
save('06-candidate-updates.svg')

begin(7, '相邻题保护：版面交错，不代表属于同一题', '参考 Row 8 相邻题场景：题号与内容优先，尺寸相似或大框相交不能作为合并依据。', 650)
for horizontal, title, good in [(30, '易错：Q25 粗框碰到上方两题，就删题或合题', False), (595, '正确：Q23、Q24、Q25 都保留', True)]:
    panel(horizontal, 116, 535, 480, title, TEAL if good else RED)
    page(horizontal+47, 171, 440, 325)
    text(horizontal+72, 230, '23. 如图甲，判断连接方式。', 20)
    text(horizontal+72, 287, '24. 如图乙，写出电路特点。', 20)
    text(horizontal+72, 339, '25. 比较两图，说明实验结论。', 20)
    for offset, caption in [(0, '图甲'),(193,'图乙')]:
        PARTS.append(f'<path d="M {horizontal+91+offset} 356 H {horizontal+231+offset} V 397 H {horizontal+91+offset} Z" fill="none" stroke="#43546c" stroke-width="2"/>')
        text(horizontal+135+offset, 429, caption, 19)
    if good:
        region(horizontal+60, 184, 412, 52, 'Q23', BLUE)
        region(horizontal+60, 241, 412, 52, 'Q24', TEAL)
        region(horizontal+60, 298, 412, 46, 'Q25 正文', ORANGE)
        region(horizontal+74, 349, 173, 94, 'Q23 图', BLUE)
        region(horizontal+266, 349, 173, 94, 'Q24 图', TEAL)
    else:
        region(horizontal+60, 184, 412, 52, 'Q23', BLUE)
        region(horizontal+60, 241, 412, 52, 'Q24', TEAL)
        region(horizontal+54, 213, 421, 240, 'Q25 粗框误吞邻题', RED)
    text(horizontal+20, 546, '直接沿用粗框，会重复包含 Q23、Q24。' if not good else '同题配图单独框；不要为画整框吞入邻题。', 20, RED if not good else TEAL)
save('07-neighbor-protection.svg')

begin(8, '答案与残缺：分别标注，如实保留', '手写答案与印刷题目分开；看不全的题目保留可见部分，并说明残缺原因。', 665)
panel(30, 116, 535, 492, '手写答案：归到最小的对应小题', TEAL)
page(65, 173, 465, 336)
text(89, 233, '8. 计算下列各式。', 22)
text(89, 302, '（1） 36 × 25 = ______', 22)
text(89, 377, '（2） 81 ÷ 9 = ______', 22)
region(81, 186, 430, 55, 'Q8 题干')
region(81, 251, 430, 61, 'Q8(1)', TEAL)
region(81, 327, 430, 61, 'Q8(2)', PURPLE)
text(379, 302, '900', 25, ORANGE)
text(379, 377, '9', 25, ORANGE)
rect(373, 280, 66, 29, ORANGE, 'none', 0, True)
rect(373, 355, 66, 29, ORANGE, 'none', 0, True)
text(449, 302, 'H1', 18, ORANGE)
text(449, 377, 'H2', 18, ORANGE)
text(89, 447, '教师批改的勾叉、分数：排除。', 20, MUTED)
text(48, 552, '手写与原题可以重叠，但要分别记录归属。', 20, TEAL)
panel(595, 116, 535, 492, '残缺题：框可见内容，标记缺头或缺尾', TEAL)
page(631, 173, 465, 336)
body(659, 234, ['…因此物体将向哪个方向运动？', '请结合上一页的实验记录作答。'], 20)
region(647, 188, 430, 89, '缺头 / 缺引用', ORANGE, True)
body(659, 424, ['9. 已知图中两条直线平行，', '根据上述条件，证明……'], 20)
region(647, 382, 430, 112, 'Q9 缺尾', BLUE, True)
text(613, 552, '补查相邻页仍不完整：保留残缺标记。', 20, TEAL)
text(613, 586, '不要补画不可见内容，也不要强行拼接。', 20, MUTED)
save('08-handwriting-incomplete.svg')
