# LaiyuanGW-VegOcc & LaiyuanGW-Real 数据使用协议（中英双语版）
# LaiyuanGW-VegOcc & LaiyuanGW-Real Data Use Agreement (Bilingual)

> **适用数据集 / Covered Dataset：** `LaiyuanGW-VegOcc`（含 `LaiyuanGW-Syn` 与 `LaiyuanGW-Real`，v1.0，共 6,458 张脱敏本地米制瓦片及无地理坐标矢量标注）
> **托管与访问模式 / Hosting & Access Mode：** Science Data Bank（科学数据银行）审批制受控访问（主入口：<https://doi.org/10.57760/sciencedb.01efy> ；海外可选受控镜像：<https://huggingface.co/datasets/TanWeiJie123/LaiyuanGW-VegOcc>）
> **审批开放时间 / Approval Schedule：** 本数据集将在关联论文正式发表后开放审批获取，论文发表前提交的访问申请将不予审批通过。 / Access requests will be approved only after the associated paper is formally published; requests submitted prior to publication will not be approved.
> **数据许可 / License：** CC BY-NC-SA 4.0（附加本协议之非商业、禁止二次分发与文物保护条款 / Subject to the non-commercial, non-redistribution, and heritage-protection terms below）

在 Science Data Bank（或官方授权的 Hugging Face 受控镜像页面）提交访问申请、下载或使用本数据集（以下简称“数据集”）前，请申请人（以下简称“使用方”）仔细阅读以下全部条款。提交访问申请或下载使用本数据集，即视为使用方已完整阅读、充分理解并同意严格遵守本协议全部约定。

By submitting an access request on Science Data Bank (or the official Hugging Face gated mirror), downloading, or using the **LaiyuanGW-VegOcc** and **LaiyuanGW-Real** benchmark dataset (the "Dataset"), the applicant (the "User") acknowledges that they have read, understood, and agreed to be legally and ethically bound by all terms below.

---

### 第一条 许可使用范围（仅限非商业学术研究与遗产保护）
### Article 1. Permitted Use (Non-Commercial Academic Research & Heritage Conservation Only)

1. 本数据集仅授予使用方**非排他性、不可转让、不可再许可**的使用权，**严格限定于非商业性质的科学研究、算法评测、教学演示及无损文化遗产保护研究**。
2. 未经数据集发布方书面授权，**严禁**将本数据集（包括原始影像、高程栅格、标注掩膜、矢量多边形以及基于本数据集训练的模型权重或衍生数据产品）用于任何商业产品开发、商业服务、付费 API、商业数据库构建或其他营利性活动。

1. The Dataset curators grant the User a **non-exclusive, non-transferable, non-sublicensable** license to use the Dataset **solely for non-commercial academic research, algorithmic benchmarking, educational instruction, and non-destructive cultural heritage conservation studies**.
2. Without prior written permission from the Dataset curators, **any commercial use**—including commercial product development, paid services, commercial APIs, proprietary databases, or for-profit deployment of the Dataset or its derivatives—is **strictly prohibited**.

---

### 第二条 禁止二次分发与第三方再托管
### Article 2. Prohibition on Redistribution and Re-Hosting

1. 使用方**不得**以任何形式将本数据集的全部或部分内容向未获授权的第三方传播、共享、转售、镜像或重新上传至任何公开或半公开网站、网盘、代码仓库或数据平台（如 GitHub、Hugging Face、Kaggle、网盘公开链接等）。
2. 同课题组之外的合作者或其他研究人员如需使用本数据集，须由其本人通过官方托管平台（Science Data Bank / 科学数据银行，或官方授权的 Hugging Face 受控镜像页面）独立提交访问申请并同意本协议。
3. 课题组内部仅限在指导教师或项目负责人监督下、直接参与同一非商业研究项目的成员在本地受控存储内使用，项目负责人须对组内合规使用承担连带管理责任。

1. The User shall **not** redistribute, share, resell, mirror, or re-upload the Dataset (in whole or in part) to any unauthorized third party or any public/semi-public website, cloud drive, code repository, or data platform.
2. External collaborators and other researchers who wish to access the Dataset must submit their own individual access requests through the official hosting platform (Science Data Bank / ScienceDB, or the official Hugging Face gated mirror) and independently accept this Agreement.
3. Within a single research group, access is restricted to group members directly participating in the approved non-commercial project on controlled local storage under the supervision of the Principal Investigator, who bears responsibility for ensuring compliance.

---

### 第三条 文化遗产保护与地理信息脱敏合规
### Article 3. Cultural Heritage Protection and Geolocation Anonymization Compliance

1. 为切实保障明长城文化遗产本体安全，本公开发布版本已对全部高分辨率影像、数字表面模型（DSM）及矢量标注进行了**彻底的地理位置脱敏处理**，完全去除了所有真实地理坐标、投影坐标系标签、`.prj` 文件及绝对海拔基准，仅保留独立局部米制相对尺度（`0.10 m/px`）。使用方仍须严格遵守《中华人民共和国文物保护法》、测绘地理信息相关法律法规以及国际文化遗产保护伦理准则（如《威尼斯宪章》）。
2. **严禁**利用本数据集或结合第三方空间数据进行任何逆向地理配准、精确点位还原，或从事任何危害、破坏、非法勘探、盗掘、非法测绘或妨碍长城文化遗产保护的行为。
3. 在公开发表的学术论文、报告或演示文稿中展示局部样本可视化时，仅允许出于学术分析目的展示必要的实验插图，不得在公开材料中推断、整理或泄露可能危及文物本体安全的敏感点位信息。

1. To safeguard Ming Dynasty Great Wall heritage sites, this released Dataset has been **completely de-georeferenced**: all real-world geographic coordinates, CRS/projection metadata, `.prj` files, corridor maps, and absolute sea-level elevation datums have been stripped, retaining only anonymized local metric scale (`0.10 m/px`). The User must nonetheless comply with the Law of the People's Republic of China on the Protection of Cultural Relics, applicable geospatial/surveying regulations, and international heritage conservation ethics (e.g., the Venice Charter).
2. The User shall **never** attempt to reverse-georeference the anonymized tiles or use the Dataset for any activity that endangers, damages, facilitates unauthorized disturbance/excavation of, or compromises the preservation of cultural heritage sites.
3. Visual examples shown in academic publications or presentations must remain strictly for scholarly illustration and must not infer, compile, or expose sensitive site-location inventories that could pose security risks to heritage monuments.

---

### 第四条 实名机构申请、审批与权限撤销
### Article 4. Institutional Application, Review, and Revocation

1. 申请访问时，使用方须如实提供**真实姓名、所属高校/科研院所或文保机构名称、官方机构邮箱**及**具体研究用途说明**。使用匿名信息、虚假身份或免费公共邮箱且无法核实科研身份的申请将被拒绝。
2. 本数据集的访问审批将在关联学术论文正式发表后统一开放；**在论文正式发表前提交的访问申请将不予审批通过**。数据集发布方保留对每份访问申请进行审核批准或拒绝的权利；若发现使用方违反本协议任何条款，发布方有权随时撤销其访问权限并要求立即删除本地留存的数据副本。

1. When submitting an access request, the User must provide truthful information, including **full name, academic/research/conservation institution, official institutional email address**, and a **concise statement of intended research purpose**. Anonymous requests or applications with unverifiable affiliations may be declined.
2. Access approval will open only after the associated scholarly manuscript is formally published; **requests submitted prior to formal publication will not be approved**. The Dataset curators reserve the right to approve or decline any application and to **revoke access at any time** if a violation of this Agreement is identified, in which case the User must promptly delete all local copies of the Dataset.

---

### 第五条 署名与引用义务
### Article 5. Attribution and Citation

1. 凡基于本数据集产出的学术论文、学位论文、技术报告、开源基准或学术演示，均须明确注明数据来源为 **LaiyuanGW-VegOcc & LaiyuanGW-Real** 数据集，并引用其官方数据仓库 DOI（以及后续正式发表的关联学术文献）。
2. 如使用方基于本数据集衍生出新的非商业学术标注或评测工具，建议遵循相同的 `CC BY-NC-SA 4.0` 共享原则并通知数据集维护方。

1. Any scholarly publication, thesis, technical report, open-source benchmark, or presentation utilizing the Dataset must explicitly acknowledge **LaiyuanGW-VegOcc & LaiyuanGW-Real** and cite the official dataset DOI (and the associated scholarly publication once publicly available).
2. Any non-commercial academic annotations or evaluation benchmarks derived from the Dataset should be shared under compatible `CC BY-NC-SA 4.0` terms without redistributing the original raw imagery or elevation files.

---

### 第六条 免责声明与违约责任
### Article 6. Disclaimer and Liability

1. 本数据集按“现状”（"AS IS"）提供，发布方不对数据的绝对完整性、无误差性或对特定工程/商业用途的适用性作任何明示或默示担保。
2. 因使用方使用本数据集或违反本协议引发的一切法律责任、损失或纠纷，由使用方自行承担，数据集发布方及所属单位不承担任何直接或间接责任。
3. 本协议以中文与英文双语书就，两种文本具有同等约束力；如两种文本在解释上存在细微差异，以更严格保护文化遗产与禁止商业滥用的条款解释为准。

1. The Dataset is provided **"AS IS"** without warranty of any kind, express or implied, regarding completeness, accuracy, or fitness for any particular engineering or commercial purpose.
2. The User assumes full responsibility for any legal liability, damages, or disputes arising from their use of the Dataset or breach of this Agreement; the curators and their affiliated institutions bear no direct or indirect liability.
3. This Agreement is executed in both Chinese and English with equal force. In the event of any discrepancy in interpretation, the interpretation offering stricter cultural heritage protection and non-commercial compliance shall prevail.

---

## 附录：Science Data Bank 访问申请填写模板 / Appendix: Access Request Template

请在 Science Data Bank（科学数据银行）数据集页面（<https://doi.org/10.57760/sciencedb.01efy>）的**申请获取 / Request Access** 表单理由栏中按以下格式填写（海外研究者亦可在官方 Hugging Face 受控镜像页面 <https://huggingface.co/datasets/TanWeiJie123/LaiyuanGW-VegOcc> 按同等字段提交申请）：

```text
Name / 姓名: [Your Full Name]
Title / 职称或身份: [e.g., Ph.D. Student / Associate Professor / Conservation Engineer]
Affiliation / 单位: [University / Research Institute / Heritage Agency]
Institutional Email / 机构邮箱: [name@university.edu]
Supervisor / PI (if student) / 导师或项目负责人: [Name & Institutional Email]
Research Purpose / 研究用途: [2-4 sentences describing your non-commercial academic research or heritage conservation study]
Agreement Confirmation / 协议确认:
I have read and agree to strictly abide by the LaiyuanGW-VegOcc & LaiyuanGW-Real Data Use Agreement (non-commercial academic research only, no redistribution, cultural heritage compliance, and mandatory citation).
本人已阅读并同意严格遵守《LaiyuanGW-VegOcc 与 LaiyuanGW-Real 数据使用协议》（仅限非商业学术研究与遗产保护、禁止二次分发、遵守文物保护合规要求并按规定引用）。
```
