import json
from typing import List, Dict, Any

from processor.query_process.base import NodeBase
from processor.query_process.state import QueryGraphState
from query_process.logger import logger
from utils.reranker_http_utils import rerank_documents

# 最多保留数量
RERANK_MAX_TOPK = 10
# 最少保留数量
RERANK_MIN_TOPK = 3
# 绝对差值阈值
RERANK_GAP_ABS = 0.5
# 相对比例阈值
RERANK_GAP_RATIO = 0.25


class NodeRerank(NodeBase):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        执行重排序
        流程: 合并多源文档 → Reranker 计算相关性 → 断崖检测动态截断
        :param state: 需包含 rrf_chunks、web_search_docs、rewritten_query
        :return: 更新后的 state，包含 reranked_docs
        """

        # 1. rrf融合结果与mcp搜索结果合并
        merged_multi_docs: List[Dict[str, Any]] = self._step_1_merge_multi_source_docs(state)

        # 2. Rerank 精排(精排打分)
        reranked_docs: List[Dict[str, Any]] = self._step_2_rerank_merged_docs(state, merged_multi_docs)

        # 3. 动态 Top_K 截取(断崖检测)
        cutoff_docs = self._step_3_cliff_cutoff(reranked_docs)

        # 4. 更新state
        state['reranked_docs'] = cutoff_docs

        return state

    def _step_1_merge_multi_source_docs(self, state: QueryGraphState) -> List[Dict[str, Any]]:
        """合并本地 RRF 结果和网络搜索结果为统一格式"""

        final_docs = []

        # 1. 获取本地 RRF 的文档
        for rrf_doc in state.get('rrf_chunks'):
            format_rrf_doc = {
                "content": rrf_doc.get('content'),
                "title": rrf_doc.get('title'),
                "chunk_id": rrf_doc.get('chunk_id'),
                "url": None,
                "source": "local"
            }
            final_docs.append(format_rrf_doc)


        # 2. 获取网络搜索结果
        for web_search in state.get('web_search_docs'):
            format_web_search_doc = {
                "content": web_search.get('snippet'),
                "title": web_search.get('title'),
                "chunk_id": None,
                "url": web_search.get('url'),
                "source": "web_search"
            }
            final_docs.append(format_web_search_doc)

        return final_docs


    def _step_2_rerank_merged_docs(self, state: QueryGraphState, merged_multi_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """使用 Reranker 模型对文档进行精排"""

        # 1、获取用户问题
        rewritten_query = state.get('rewritten_query')

        # 2、获取文档内容：content
        contents = [doc.get('content') for doc in merged_multi_docs]

        # 2、把用户问题 + 文档，一起传入工具类方法，获取每个文档的分数
        rerank_scores = rerank_documents(rewritten_query,contents)

        # 3、把返回的文档分数，添加到文档字典中
        new_docs =  [{**doc, "score":score} for doc, score in zip(merged_multi_docs,rerank_scores)]

        # 4、排序
        sorted_docs = sorted(new_docs, key=lambda x: x.get('score'), reverse=True)

        return sorted_docs

    def _step_3_cliff_cutoff(self, ranked_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """断崖检测：动态 Top_K 截取"""

        # 1. 明确边界值： 最多/最少保留的条数
        max_keep = min(len(ranked_docs), RERANK_MAX_TOPK)
        min_keep = min(RERANK_MIN_TOPK, max_keep)
        logger.info(f"max_keep: {max_keep}, min_keep: {min_keep}")

        # 默认截断位置
        cutoff_pos = max_keep


        for idx in range(min_keep - 1, max_keep -1):
            # 获取当前切片分数
            current_score = ranked_docs[idx].get('score')
            # 获取下一个切片分数
            next_score = ranked_docs[idx+1].get('score')

            # 判断：容错处理
            if current_score is None or next_score is None:
                continue

            # 计算相邻文档的绝对差值
            abs_gap = current_score - next_score
            # 计算相邻文档的相对比例差值
            rel_gap = abs_gap /  (abs(current_score) + 1e-6)

            # 判断是否达到断崖条件
            if abs_gap >= RERANK_GAP_ABS or rel_gap >= RERANK_GAP_RATIO:
                cutoff_pos = idx + 1
                break

        # 列表切面，[开始位置默认0 : 结束位置（不包含）]
        return ranked_docs[:cutoff_pos]



if __name__ == "__main__":

    node = NodeRerank() 

    state = { "web_search_docs": [
        {
            "snippet": "tech.huanqiu.com zh-Hans article Brother HAK180烫金机正式发布，满足高端文印需求 据悉，Brother HAK180烫金机集合了Brother始终坚持的高质量与高性价比的产品力，赋能其“无版烫印”、“多页连续烫金”、“纤毫毕现品质呈现”多重创新技术，提升用户烫金体验，为高端文印与商务交流提供更优质、更创新的解决方案 /e3pmh164r/e3pmh16qj <article><section data-type=\"rtext\"><p>随着文印市场产业发展与用户需求调整，整个行业呈现需求精细化、多样化的趋势。基于行业快速发展前景，高端文印市场的需求正日益突显。</p><p>为满足高端文印市场对于个性化烫金需求，解决繁杂制版工序及成本高企等的诸多困扰，兄弟(中国)商业有限公司正式发布Brother HAK180烫金机，融汇“便捷使用”和“精品烫印”于一身。</p><p><img data-alt=\"Brother HAK180烫金机\" src=\"//img.huanqiucdn.cn/dp/api/files/imageDir/ee1cccb800ebdfd07c4e24f01a129fc3.png?imageView2/2/w/750\" /></p><p>据悉，Brother HAK180烫金机集合了Brother始终坚持的高质量与高性价比的产品力，赋能其“无版烫印”、“多页连续烫金”、“纤毫毕现品质呈现”多重创新技术，提升用户烫金体验，为高端文印与商务交流提供更优质、更创新的解决方案。</p><p>兄弟(中国)全新推出的Brother HAK180烫金机，采用“无版烫金”技术，不仅降低私人定制成本，大幅提升工作效率，还能满足私人定制专属烫金需求。</p><p>面对个性化烫金需求时，Brother烫金机HAK180告别手送的烦杂流程，实现多页自动连续烫金。无版烫金的技术搭配连续烫金的能力，向来宾展示Brother HAK180烫金机宛如“魔术表演”般的多样魅力。</p><p>HAK180烫金机还广泛支持各类纸张，胜任各式复杂情况，高效便捷地完成繁重任务。除此之外，Brother HAK180烫金机凭借其优异的表现，广泛适用于各类场景。比如精美邀请函，高档菜单与座位卡，激励学子的金色奖状等各类需要高品质，个性化定制的场景，满足学校，商务公司，高档宴会酒店等多用户需求。</p><p><img data-alt=\"可用于婚礼邀请函等多种生活、工作场景\" src=\"//img.huanqiucdn.cn/dp/api/files/imageDir/11ab3fea12ef2fc236ae0e6bb6f6f834.png?imageView2/2/w/750\" /></p><p>在无版烫金与读秒烫金的基础之上，Brother HAK180烫金机采用“金”“银”“红”三色烫金薄膜设计，让烫金效果达到纤毫毕现的水准。无论是纤细线条，亦或是微小字体，都能精准呈现。清晰的烫印效果，杜绝棱角、毛边、断线、模糊等恼人问题。同时烫印的内容耐得住长期保存，即便用手指刮抠也不会掉色或脱落。</p><p><img data-alt=\"部分烫金作品展示\" src=\"//img.huanqiucdn.cn/dp/api/files/imageDir/5a4044832bc2114b13c6c46c53483451.png?imageView2/2/w/750\" /></p></section></article> 环球网版权作品，未经书[]1794267002736",
            "title": "Brother HAK180烫金机正式发布，满足高端文印需求",
            "url": "https://m.huanqiu.com/article/466lQrab1kv"
        },
        {
            "snippet": "在邀请函、贺卡或者是红包上轻松呈现出流光溢彩的烫金效果，随着兄弟（中国）23日正式推出的Brother HAK180烫金机而成为现实。这款体形轻巧烫印机的面市，改变了以往需要到工厂定制才能实现烫金文印品的历史。个人用户只需在纸张介质上使用激光打印机打印好内容，再放入兄弟烫金机HAK180中，即可实现一键烫印，省去繁杂的软件编辑、电脑连接过程。近年来，文印市场逐渐呈现精细化发展趋势，拥有核心技术的兄弟烫金机HAK180则恰好是可以满足高端文印需求的一款产品。为了让更多用户体验这股“金色能量”，兄弟（中国）携全新烫金机Brother HAK180，以“引领鎏金岁月，创新成就JIN界”为发布会主题，于12月23日，带来了一场线上多平台直播，线下多地共享的双线联动发布会，向中国用户全方位展示烫金之美。[]据介绍，HAK180烫金机广泛支持各类纸张，胜任各式复杂情况，可高效便捷地为用户完成繁重任务。另外，HAK180烫金机在无版烫金与读秒烫金的基础之上，采用“金”“银”“红”三色烫金薄膜设计，让烫金效果达到纤毫毕现的水准。无论是纤细线条，亦或微小字体，都能精准呈现。清晰的烫印效果，杜绝棱角、毛边、断线、模糊等恼人问题。同时烫印的内容耐得住长期保存，即便用手指刮抠也不会掉色或脱落，高品质烫金将为用户带来无可替代的体验。整体上，做为凝聚着百年企业核心技术的Brother HAK180烫金机集合了兄弟集团始终坚持的高质量与高性价比的产品力，赋能其“无版烫印”、“多页连续烫金”、“纤毫毕现品质呈现”多重创新技术，以提升用户烫金体验，为高端文印与商务交流提供更优质、更创新的解决方案。[]顺应市场的需求，兄弟（中国）面向中国市场推出的Brother HAK180烫金机，以“无版烫金”技术，不仅降低私人定制成本，大幅提升工作效率，还能满足私人定制专属烫金需求，从而正在获得越来越多中国客户的青睐。了解《环球时报》的三观请长按下方二维码关注我们or回到文章顶部，点击环球时报 （微信公众号ID：hqsbwx）原标题：《兄弟（中国）发布烫金机，满足高端文印需求》",
            "title": "兄弟（中国）发布烫金机，满足高端文印需求_澎湃号·媒体_澎湃新闻-The Paper",
            "url": "https://www.thepaper.cn/newsDetail_forward_15996505"
        },
        {
            "snippet": "本报特约记者 赵乾在邀请函、贺卡或者是红包上轻松呈现出流光溢彩的烫金效果，随着兄弟（中国）23日正式推出的Brother HAK180烫金机而成为现实。这款体形轻巧烫印机的面市，改变了以往需要到工厂定制才能实现烫金文印品的历史。个人用户只需在纸张介质上使用激光打印机打印好内容，再放入兄弟烫金机HAK180中，即可实现一键烫印，省去繁杂的软件编辑、电脑连接过程。近年来，文印市场逐渐呈现精细化发展趋势，拥有核心技术的兄弟烫金机HAK180恰好是可以满足高端文印需求的一款产品。为了让更多用户体验这股“金色能量”，兄弟（中国）携全新烫金机Brother HAK180，以“引领鎏金岁月，创新成就JIN界”为发布会主题，于12月23日，带来了一场线上多平台直播，线下多地共享的双线联动发布会，向中国用户全方位展示烫金之美。[]顺应市场的需求，兄弟（中国）面向中国市场推出的Brother HAK180烫金机，以“无版烫金”技术，不仅降低私人定制成本，大幅提升工作效率，还能满足私人定制专属烫金需求，正在获得越来越多中国客户的青睐。[]据介绍，HAK180烫金机广泛支持各类纸张，胜任各式复杂情况，可高效便捷地为用户完成繁重任务。另外，HAK180烫金机在无版烫金的基础之上，采用“金”“银”“红”三色烫金薄膜设计，让烫金效果达到纤毫毕现的水准。无论是纤细线条，抑或微小字体，都能精准呈现。清晰的烫印效果，杜绝棱角、毛边、断线、模糊等恼人问题。同时烫印的内容耐得住长期保存，即便用手指刮抠也不会掉色或脱落，高品质烫金将为用户带来无可替代的体验。整体上，作为凝聚着百年企业核心技术的Brother HAK180烫金机集合了兄弟集团始终坚持的高质量与高性价比的产品力，赋能其“无版烫印”“多页连续烫金”“纤毫毕现品质呈现”多重创新技术，以提升用户烫金体验，为高端文印与商务交流提供更优质、更创新的解决方案。",
            "title": "兄弟（中国）发布烫金机，满足高端文印需求",
            "url": "https://finance.huanqiu.com/article/469dLVU5RH5"
        }
    ],
    "rrf_chunks": [
        {
            "chunk_id": 471297051305970225,
            "item_name": "HAK 180 烫金机",
            "content": "## HAK 180 烫金机\n\n产品安全手册（简体中文）\n\n感谢您购买 **HAK 180** 烫金机。\n\n在使用本设备之前，请先阅读本手册，包括所有预防措施。阅读本手册后，请妥善保管。\n\n有关使用本设备的更多信息，请参阅使用说明书，其可在兄弟 (中国)商业有限公司技术服务支持网站 [**http://www.95105369.com/Web/Manuals.aspx**](http://www.95105369.com/Web/Manuals.aspx) 上找到。建议您先通读使用说明书，再使用本设备。\n\n如需获得常见问题解答、故障排除和说明书，请访问\n\n[**http://www.95105369.com**](http://www.95105369.com)。\n\n对于本设备所有者不遵守本指南中规定的说明操作而导致的损害，**Brother** 不承担任何责任。\n\n•\t对于保养、调整或维修事宜，请联系 Brother 呼叫中心或您当地的Brother 经销商。\n\n•\t如果本设备工作不正常或发生任何错误，请关闭本设备，拔下所有电缆，然后联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t本文档中提供的信息可能会随时更改，恕不另行通知。\n\n•\t严禁未经授权擅自复制或重制本文档的任何部分或全部内容。\n\n•\t请注意，对于使用通过本设备制作的产品造成的任何损坏或利润损失，或者故障、维修导致的数据消失或更改，或者第三方提出的任何索赔，我们不承担任何责任。\n"
        },
        {
            "chunk_id": 471297051305970230,
            "item_name": "HAK 180 烫金机",
            "content": "## 设备\n\n•\t将本设备放置在平整、水平且稳定的表面上（如桌面），避免震动和冲击。\n\n•\t将本设备放置在通风良好的环境中。\n\n•\t为了防止人员受伤，请谨慎操作，避免将手指放置在图中所示的区域中。\n\n![图示警告：禁止将手指伸入打印机内部齿轮与滚轮间隙，以防夹伤。](http://192.168.88.133:9000/knowledge-base-v1/49812efc7978e0e2fa2a96cc2933c604.jpg)\n\n![图示禁止手伸入打印机进纸口的危险操作警示。](http://192.168.88.133:9000/knowledge-base-v1/158faabbb8e1ab26b1236028b1b6415f.jpg)\n"
        },
        {
            "chunk_id": 471297051305970228,
            "item_name": "HAK 180 烫金机",
            "content": "## 设备\n\n•\t请勿将本设备放在化学品附近，或者将本设备放置在可能会泼溅到化学品的位置。万一化学品接触本设备，则存在火灾或触电的风险。特别是有机溶剂或液体（如苯、油漆稀释剂、抛光剂或除臭剂）可能导致塑料盖和 / 或电缆溶解或分解，从而产生火灾或触电的风险。这些化学品或其他化学品可能导致本设备故障或褪色。\n\n•\t本设备的包装中使用了塑料袋。塑料袋并不是玩具。为避免窒息的危险，请将这些塑料袋远离婴儿和儿童，并正确弃置这些塑料袋。\n\n•\t对于使用起搏器的用户 :\n\n本设备可能会产生弱磁场。如果您在本设备附近感觉到起搏器工作不正常，请远离本设备，并立即咨询医生。\n\n•\t使用本设备之后短时间内，本设备的一些内部零件仍然处于极热状态。打开前盖时，请勿触摸以灰色标记的区域。存在烧伤的风险。先等待设备冷却下来，再触摸设备的内部零件。\n\n![图示禁止用手触摸打印机内部灰色标记区域，以防烫伤。](http://192.168.88.133:9000/knowledge-base-v1/df098f3c4d958b2f9b27a9333796a2f8.jpg)\n\n![两张警示图示，显示打印机内部高温（170°C/338°F）及禁止触摸、蒸汽等安全警告。](http://192.168.88.133:9000/knowledge-base-v1/be5c64b648abc134d14eb88193093edb.jpg)\n\n儎⑟ഴḽ䆜઀ᛞ࠽ व䀜᪮儎⑟Ⲻ䇴༽䜞ԬȾ\n\n![一只手正在操作打开的打印机内部的硒鼓或转印组件。](http://192.168.88.133:9000/knowledge-base-v1/278fe4e39717bba2bc92c7776ee95aa8.jpg)"
        },
        {
            "chunk_id": 471297051305970224,
            "item_name": "HAK 180 烫金机",
            "content": "D01WD7001-00\n\nSCHN\n"
        },
        {
            "chunk_id": 471297051305970238,
            "item_name": "HAK 180 烫金机",
            "content": "## 产品中有害物质的名称及含量\n\n<table><tbody><tr><td>型号</td><td\n\ncolspan=\"6\">有害物质</td></tr><tr><td>HAK180</td><td>铅</td><td>汞</td><td>镉</td><td>六价铬</td><td>多溴联苯</td><td>多溴二苯醚</td></tr><tr><td>部件名称</td><td>(Pb)</td><td>(Hg)</td><td>(Cd)</td><td>(Cr(VI))</td><td>(PBB)</td><td>(PBDE)</td></tr><tr><td>框架L单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>框架R单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>中框架单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>框架</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>顶盖单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>进纸器单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>热熔器</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>盖板</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>标签</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>金属薄片保持单元</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>主电路板</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>低压电源电路板</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>选配件</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>包装材料</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr></tbody></table>"
        },
        {
            "item_name": "HAK 180 烫金机",
            "content": "## 设备\n\n如果遵守了操作说明进行操作，但是设备不能正确运行，请仅调整操作说明中涵盖的控制。错误调整其他控制可能导致损坏并且通常需要合格技术进行全面工作以将本设备恢复到正常操作。Brother不建议使用 Brother 正品烫金膜盒以外的其他品牌烫金膜盒。如果使用与本设备不兼容的耗材导致损坏本设备的任何零件，由此导致的任何维修可能不在保修范围内。\n",
            "chunk_id": 471297051305970233
        }
    ],
    "rewritten_query": "HAK 180 烫金机是什么？",
    }

    result = node(state)
    logger.info(json.dumps(result, ensure_ascii=False, indent=4))
