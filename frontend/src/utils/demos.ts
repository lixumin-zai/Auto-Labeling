import { COLORS } from "../types/common";
import type { Project, Shape } from "../types/grounding";
import { DEFAULT_QUESTION_DET_POLICY } from "../types/questionDet";

const poly = (coords: number[][]): Shape => ({
  kind: "polygon",
  operation: "add",
  points: coords.map(([x, y]) => ({ x, y })),
});

export function createGroundingDemo(): Project {
  return {
    version: 1,
    task: "grounding",
    name: "日常空间示例项目",
    images: [
      {
        id: "living-room",
        name: "living_room_01.jpg",
        src: "/images/living-room.jpg",
        width: 1600,
        height: 1200,
        status: "annotating",
        elements: [
          {
            id: "sofa",
            name: "棕色皮质沙发",
            color: COLORS[0],
            visible: true,
            shapes: [
              poly([
                [1031, 637], [1072, 636], [1124, 600], [1185, 607], [1218, 581],
                [1298, 605], [1396, 632], [1430, 626], [1514, 647], [1600, 672],
                [1600, 1029], [1547, 1038], [1553, 1085], [1518, 1088], [1515, 1042],
                [1249, 1031], [1241, 1085], [1218, 1083], [1216, 1021], [1130, 951],
                [1114, 860], [1060, 821], [1034, 772],
              ]),
            ],
          },
          {
            id: "table",
            name: "圆形木质茶几",
            color: COLORS[1],
            visible: true,
            shapes: [
              poly([
                [633, 785], [647, 770], [695, 755], [765, 748], [833, 744],
                [906, 755], [964, 776], [984, 795], [982, 813], [956, 833],
                [955, 899], [889, 902], [888, 920], [831, 922], [830, 959],
                [808, 959], [807, 925], [664, 901], [654, 851], [649, 832], [634, 811],
              ]),
            ],
          },
          {
            id: "chair-front",
            name: "前景白色单椅",
            color: COLORS[2],
            visible: true,
            shapes: [
              poly([
                [111, 692], [159, 696], [203, 757], [253, 809], [319, 800],
                [420, 808], [466, 835], [476, 893], [489, 1059], [113, 1157],
                [102, 1016], [87, 879], [71, 815], [78, 743], [98, 748],
              ]),
            ],
          },
          {
            id: "chair-back",
            name: "后方白色单椅",
            color: COLORS[3],
            visible: true,
            shapes: [
              poly([
                [326, 626], [473, 606], [499, 691], [565, 691], [609, 704],
                [615, 740], [617, 817], [582, 821], [579, 783], [473, 802],
                [465, 837], [441, 833], [434, 793], [321, 756], [309, 704],
                [307, 654], [324, 650],
              ]),
            ],
          },
          {
            id: "table-center",
            name: "茶几中心点",
            color: COLORS[4],
            visible: true,
            shapes: [{ kind: "point", operation: "add", points: [{ x: 810, y: 790 }] }],
          },
        ],
        expressions: [
          { id: "exp-1", text: "白色单椅", category: "基础类别", elementIds: ["chair-front", "chair-back"] },
          { id: "exp-2", text: "靠近窗户的沙发", category: "空间与方位", elementIds: ["sofa"] },
          { id: "exp-3", text: "茶几左侧从前数第一把椅子", category: "序数", elementIds: ["chair-front"] },
          { id: "exp-4", text: "摆放在客厅中央的圆形茶几", category: "空间与方位", elementIds: ["table"] },
          { id: "exp-5", text: "茶几桌面中心点", category: "点", elementIds: ["table-center"] },
          { id: "exp-6", text: "画面中的绿色落地灯", category: "无目标 / 拒识", elementIds: [] },
        ],
      },
      ...[
        ["dining-room", "dining_room_02.jpg", 1600, 900],
        ["bedroom", "bedroom_03.jpg", 1600, 1600],
        ["studio", "workspace_04.jpg", 1600, 1068],
        ["reading-corner", "reading_corner_05.jpg", 1600, 900],
        ["kitchen", "kitchen_06.jpg", 1600, 1067],
      ].map(([id, name, width, height]) => ({
        id: id as string,
        name: name as string,
        src: `/images/${id}.jpg`,
        width: width as number,
        height: height as number,
        status: "pending" as const,
        elements: [],
        expressions: [],
      })),
    ],
  };
}

function renderDemoExamPage(pageNumber: number): string {
  const canvas = document.createElement("canvas");
  canvas.width = 1000;
  canvas.height = 1280;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#1f2937";
  if (pageNumber === 1) {
    ctx.font = "bold 40px sans-serif";
    ctx.fillText("数学单元练习卷（示例套卷）", 230, 106);
    ctx.font = "24px sans-serif";
    ctx.fillStyle = "#4b5563";
    ctx.fillText("姓名 ______________        班级 ______________        第 1 页（共 2 页）", 100, 174);
    ctx.fillStyle = "#d1d5db";
    ctx.fillRect(85, 206, 830, 2);
    ctx.fillStyle = "#111827";
    ctx.font = "bold 28px sans-serif";
    ctx.fillText("一、计算与几何应用", 90, 266);
    ctx.font = "26px sans-serif";
    ctx.fillText("1. 计算下列各题：", 95, 336);
    ctx.fillText("（1） 36 × 25 + 100                         （2） 81 ÷ 9 − 3", 125, 404);
    ctx.fillText("2. 一个长方形的周长是 30 厘米，长是 9 厘米。", 95, 560);
    ctx.fillText("   求这个长方形的面积是多少平方厘米？", 95, 614);
    ctx.fillText("3. 观察右图，写出阴影部分占整个图形的几分之几。", 95, 815);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillRect(140, 868, 180, 110);
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 2;
    for (let i = 0; i < 5; i++) ctx.strokeRect(140 + i * 60, 868, 60, 110);
  } else {
    ctx.font = "24px sans-serif";
    ctx.fillStyle = "#4b5563";
    ctx.fillText("数学单元练习卷 · 续页                                 第 2 页（共 2 页）", 95, 96);
    ctx.fillStyle = "#d1d5db";
    ctx.fillRect(85, 122, 830, 2);
    ctx.fillStyle = "#111827";
    ctx.font = "26px sans-serif";
    ctx.fillText("4. 某班开展阅读活动，小明第一天读了 24 页，第二天读了", 95, 224);
    ctx.fillText("   剩余页数的一半，还剩 18 页未读。这本书共有多少页？", 95, 276);
    ctx.fillText("5. 附加题：用 4 个完全相同的直角三角形拼成大正方形，", 95, 520);
    ctx.fillText("   请写出大正方形边长与直角边之间的关系。", 95, 574);
  }
  return canvas.toDataURL("image/png");
}

export function createQuestionDetDemo(): Project {
  const p1 = renderDemoExamPage(1);
  const p2 = renderDemoExamPage(2);
  return {
    version: 1,
    task: "question-det",
    name: "数学单元练习卷（示例套卷）",
    images: [
      {
        id: "exam-demo-p01",
        name: "数学练习卷_P01.png",
        src: p1,
        width: 1000,
        height: 1280,
        status: "pending",
        elements: [],
        expressions: [],
      },
      {
        id: "exam-demo-p02",
        name: "数学练习卷_P02.png",
        src: p2,
        width: 1000,
        height: 1280,
        status: "pending",
        elements: [],
        expressions: [],
      },
    ],
    questionDocument: {
      schema_version: "1.0",
      document_id: "exam-demo-doc",
      document_name: "数学单元练习卷（示例套卷）",
      policy: DEFAULT_QUESTION_DET_POLICY,
      pages: [
        {
          page_index: 0,
          image_id: "exam-demo-p01",
          image_name: "数学练习卷_P01.png",
          width: 1000,
          height: 1280,
          printed_page_no: "1",
          layout_type: "single_column",
          column_splits_norm: [],
          section_titles: ["一、计算与几何应用"],
          review_status: "annotating",
          regions: [
            {
              region_id: "p0_r01",
              page_index: 0,
              q_label: "Q1",
              bind_id: "bind_p0_q1",
              root_bind_id: "bind_p0_q1",
              category: "question_stem",
              polygon_norm: [[85, 240], [420, 240], [420, 275], [85, 275]],
              polygon_px: [[85, 307], [420, 307], [420, 352], [85, 352]],
              bbox_norm: [85, 240, 420, 275],
              bbox_px: [85, 307, 420, 352],
              part_index: 1,
              part_total: 1,
              column_index: 0,
              printed_no: "1",
              completeness: "complete",
              color: "#2563eb",
              first_line_snippet: "1. 计算下列各题：",
            },
            {
              region_id: "p0_r02",
              page_index: 0,
              q_label: "Q1(1)",
              bind_id: "bind_p0_q1_1",
              root_bind_id: "bind_p0_q1",
              parent_bind_id: "bind_p0_q1",
              category: "sub_question",
              polygon_norm: [[115, 290], [460, 290], [460, 330], [115, 330]],
              polygon_px: [[115, 371], [460, 371], [460, 422], [115, 422]],
              bbox_norm: [115, 290, 460, 330],
              bbox_px: [115, 371, 460, 422],
              part_index: 1,
              part_total: 1,
              column_index: 0,
              printed_no: "1",
              completeness: "complete",
              color: "#0284c7",
              first_line_snippet: "（1）36 × 25 + 100",
            },
            {
              region_id: "p0_r03",
              page_index: 0,
              q_label: "Q1(2)",
              bind_id: "bind_p0_q1_2",
              root_bind_id: "bind_p0_q1",
              parent_bind_id: "bind_p0_q1",
              category: "sub_question",
              polygon_norm: [[510, 290], [830, 290], [830, 330], [510, 330]],
              polygon_px: [[510, 371], [830, 371], [830, 422], [510, 422]],
              bbox_norm: [510, 290, 830, 330],
              bbox_px: [510, 371, 830, 422],
              part_index: 1,
              part_total: 1,
              column_index: 0,
              printed_no: "2",
              completeness: "complete",
              color: "#0284c7",
              first_line_snippet: "（2）81 ÷ 9 − 3",
            },
            {
              region_id: "p0_r04",
              page_index: 0,
              q_label: "Q2",
              bind_id: "bind_p0_q2",
              root_bind_id: "bind_p0_q2",
              category: "question",
              polygon_norm: [[85, 412], [820, 412], [820, 498], [85, 498]],
              polygon_px: [[85, 527], [820, 527], [820, 637], [85, 637]],
              bbox_norm: [85, 412, 820, 498],
              bbox_px: [85, 527, 820, 637],
              part_index: 1,
              part_total: 1,
              column_index: 0,
              printed_no: "2",
              completeness: "complete",
              color: "#0f766e",
              first_line_snippet: "2. 一个长方形的周长是 30 厘米",
            },
          ],
        },
        {
          page_index: 1,
          image_id: "exam-demo-p02",
          image_name: "数学练习卷_P02.png",
          width: 1000,
          height: 1280,
          printed_page_no: "2",
          layout_type: "single_column",
          column_splits_norm: [],
          section_titles: [],
          review_status: "pending",
          regions: [],
        },
      ],
      relations: [
        {
          relation_id: "rel_demo_01",
          type: "sub_question_of",
          source_bind_id: "bind_p0_q1_1",
          target_bind_id: "bind_p0_q1",
          cross_page: false,
          note: "",
        },
        {
          relation_id: "rel_demo_02",
          type: "sub_question_of",
          source_bind_id: "bind_p0_q1_2",
          target_bind_id: "bind_p0_q1",
          cross_page: false,
          note: "",
        },
      ],
      entities: [],
      macro_boxes: [],
    },
  };
}
