"""RAG 评估测试题 v3 —— 基于 data/ 实际文档出题

20 道题：16 正样本 + 4 负样本
难度分层：L1(5题) / L2(5题) / L3(4题) / L5(2题模糊边界) + L4(4题负样本)

出题原则：
1. 每道题都能在 data/ 的文档中找到答案
2. 问题用场景化语言，不直接抄文档标题
3. golden_answer 提供评分参照，使 Answer Correctness 可计算
4. 负样本选自知识库完全没有的领域 + 相似技术干扰项（如 React vs Vue）
"""

TEST_QUESTIONS = [
    # ======================================================================
    # L1 基础题（单文档直接可答）
    # ======================================================================
    {
        "id": 1,
        "domain": "FastAPI",
        "difficulty": "L1",
        "negative": False,
        "question": "前端跑在 localhost:3000，后端跑在 localhost:8000，浏览器报了跨域错误，FastAPI 里怎么配置 CORS 解决？",
        "golden_answer": "使用 fastapi.middleware.cors.CORSMiddleware，通过 app.add_middleware() 添加，设置 allow_origins 为前端地址列表如 ['http://localhost:3000']，同时可配置 allow_methods、allow_headers、allow_credentials 等参数。也可以设置 allow_origins=['*'] 允许所有来源。",
    },
    {
        "id": 2,
        "domain": "Vue3",
        "difficulty": "L1",
        "negative": False,
        "question": "Vue3 模板里放了太多计算逻辑导致代码很乱，应该用什么方式把计算逻辑抽出来？",
        "golden_answer": "应该使用 computed 计算属性。用 computed() 函数定义一个响应式派生值，它会自动追踪依赖并在依赖变化时重新计算，而且有缓存机制——只有依赖变化时才重新求值。相比直接在模板写表达式，computed 让模板更干净，逻辑更可维护。",
    },
    {
        "id": 3,
        "domain": "FastAPI",
        "difficulty": "L1",
        "negative": False,
        "question": "我想给 FastAPI 的每个请求记录处理耗时，应该用什么机制来实现？怎么加到响应头里？",
        "golden_answer": "使用中间件（Middleware）。通过 @app.middleware('http') 装饰器定义中间件函数，接收 request 和 call_next 参数。在 call_next 前后用 time.perf_counter() 计时，计算差值后添加到响应的自定义头如 X-Process-Time 中。注意多个中间件的执行顺序是栈式：最后添加的最外层，请求时先执行，响应时后执行。",
    },
    {
        "id": 4,
        "domain": "Pydantic",
        "difficulty": "L1",
        "negative": False,
        "question": "Pydantic 模型里怎么让一个字段只能接受特定几个值？比如 status 只能是 'active' 或 'inactive'？",
        "golden_answer": "使用 Field() 函数配合约束参数，或者用 Literal 类型注解。例如 status: Literal['active', 'inactive']，Pydantic 会自动校验。也可以用 Field(pattern=...) 做正则匹配，或用自定义 field_validator 做更复杂的校验逻辑。",
    },
    {
        "id": 5,
        "domain": "Docker",
        "difficulty": "L1",
        "negative": False,
        "question": "Docker 容器和传统虚拟机最大的区别是什么？什么场景应该优先用容器？",
        "golden_answer": "Docker 容器共享宿主机操作系统内核，通过 cgroups 和 namespaces 实现进程级隔离，启动快、资源开销小；虚拟机通过 Hypervisor 模拟完整硬件，每个 VM 有独立操作系统内核，隔离性强但资源消耗大。适合用容器的场景：微服务架构、CI/CD 流水线、高密度部署、快速弹性伸缩。需要强隔离、不同操作系统或极高安全要求的场景选虚拟机。",
    },

    # ======================================================================
    # L2 实操题（需要理解文档中的多个概念）
    # ======================================================================
    {
        "id": 6,
        "domain": "FastAPI",
        "difficulty": "L2",
        "negative": False,
        "question": "FastAPI 路由里，路径参数、查询参数和请求体能同时用吗？三种参数分别怎么声明？有没有什么限制？",
        "golden_answer": "可以同时使用。路径参数在路由路径中声明如 @app.get('/items/{item_id}')，函数参数直接同名即可；查询参数是函数参数中不属于路径参数且不是 Pydantic 模型的简单类型，自动识别为查询参数；请求体用 Pydantic 模型类型注解声明。限制：路径参数是必填的，查询参数可以有默认值变成可选，请求体参数如果声明为 Pydantic 模型则 FastAPI 自动从请求体中读取。三者可以任意组合。",
    },
    {
        "id": 7,
        "domain": "Vue3",
        "difficulty": "L2",
        "negative": False,
        "question": "Vue3 的 ref 和 reactive 有什么区别？响应式数据定义后怎么在 <script setup> 里访问和修改？",
        "golden_answer": "ref 用于包装任意类型的值（包括基本类型和对象），访问和修改需要用 .value；reactive 用于包装对象类型，直接访问属性不需要 .value，但不能替换整个对象（会丢失响应式）。在 <script setup> 中，ref 定义的变量在模板中会自动解包不需要 .value，但 JS 代码中必须用 .value。reactive 的对象在模板和 JS 中直接使用属性即可。ref 更灵活通用，reactive 适合复杂对象且不想写 .value 的场景。",
    },
    {
        "id": 8,
        "domain": "Pydantic",
        "difficulty": "L2",
        "negative": False,
        "question": "Pydantic v2 的 field_validator 和 model_validator 有什么区别？什么时候用 field 级别的，什么时候用 model 级别的？",
        "golden_answer": "field_validator 用于验证单个字段，在字段值被赋值时触发，可以访问当前字段的值和 ValidationInfo（包含其他已校验字段）。model_validator 用于验证整个模型，在所有字段校验完成后触发，可以同时访问所有字段做跨字段校验。field 级别适合单字段规则如长度限制、格式校验；model 级别适合需要多个字段联合判断的场景，如 password 和 confirm_password 一致性校验。还有 before/after/wrap 三种模式控制执行时机。",
    },
    {
        "id": 9,
        "domain": "FastAPI",
        "difficulty": "L2",
        "negative": False,
        "question": "FastAPI 里怎么实现用户登录认证？OAuth2 + JWT 的完整流程是怎样的？",
        "golden_answer": "使用 OAuth2PasswordBearer 作为认证方案，通过 fastapi.security 导入。流程：1) 用户提交用户名密码到 /token 端点；2) 服务端验证后使用 python-jose 库创建 JWT token，包含用户标识和过期时间；3) 用 passlib 对密码做哈希存储和验证；4) 后续请求在 Authorization 头带 Bearer token；5) 通过依赖注入 Depends 解析和验证 token。FastAPI 的 OAuth2PasswordRequestForm 自动从表单提取用户名密码。",
    },
    {
        "id": 10,
        "domain": "Vue3",
        "difficulty": "L2",
        "negative": False,
        "question": "Vue3 父子组件之间怎么传数据？父传子和子传父分别用什么方式？",
        "golden_answer": "父传子用 props：父组件在子组件标签上用 v-bind 或直接赋值传递，子组件用 defineProps() 声明接收，可以指定类型、默认值和必填。子传父用 events：子组件用 defineEmits() 声明可触发的事件，通过 emit('eventName', payload) 触发；父组件在子组件标签上用 v-on 或 @ 监听事件。此外还有 provide/inject 可以实现跨层级传递而不需要逐层 props。",
    },

    # ======================================================================
    # L3 综合/对比题（需要跨文档或多概念串联）
    # ======================================================================
    {
        "id": 11,
        "domain": "FastAPI",
        "difficulty": "L3",
        "negative": False,
        "question": "FastAPI 里中间件（Middleware）和依赖注入（Depends）都能在请求处理前后执行代码，它们有什么区别？什么场景该用哪个？",
        "golden_answer": "中间件工作在更底层，对每个请求/响应全局生效，在路由匹配之前执行，适合日志记录、CORS、请求计时等全局横切关注点。Depends 依赖注入工作在路由级别，可以精确控制哪些路由使用哪些依赖，支持嵌套依赖和 yield 语法做资源清理，适合认证授权、数据库会话管理、参数校验等。中间件执行顺序是栈式（后进先出），Depends 的 yield 退出代码在中间件之后执行。全局功能用中间件，按需的功能用 Depends。",
    },
    {
        "id": 12,
        "domain": "Vue3",
        "difficulty": "L3",
        "negative": False,
        "question": "Vue3 的 computed 和 watch 从使用场景上有什么本质区别？能不能用 computed 替代 watch？反过来呢？",
        "golden_answer": "computed 用于派生数据——根据已有响应式数据计算出一个新值，有缓存且自动追踪依赖，适合模板中需要的格式化/过滤/聚合等场景。watch 用于副作用——监听数据变化后执行异步操作、修改 DOM、调用 API 等，不返回值而是执行操作。computed 不能替代 watch：computed 是同步纯计算，不能做异步请求；watch 不能替代 computed：watch 没有缓存且不返回值给模板使用。如果需求是「当 X 变化时做 Y」，用 watch；如果需求是「根据 X 算出 Z 并显示」，用 computed。",
    },
    {
        "id": 13,
        "domain": "FastAPI",
        "difficulty": "L3",
        "negative": False,
        "question": "FastAPI 处理文件上传时，单个文件和多个文件分别怎么写？大文件上传怎么避免内存溢出？",
        "golden_answer": "单个文件用 UploadFile 类型注解，多个文件用 List[UploadFile]。UploadFile 提供异步接口（.read()、.write()、.seek()），相比 UploadFile 对应的字节流，它会把大文件写入磁盘临时文件而非全加载到内存。在路由函数中用 file.filename 获取文件名，用 await file.read() 读取内容。处理大文件时应该分块读取而非一次性读取全部，或者使用 file.file 直接访问底层的 Python 文件对象做流式处理。还可以配置请求体大小限制和超时时间。",
    },
    {
        "id": 14,
        "domain": "Vue3",
        "difficulty": "L3",
        "negative": False,
        "question": "Vue3 的 provide/inject 和 props/emits 都是组件通信方式，它们各自适合什么场景？provide/inject 有什么坑需要注意？",
        "golden_answer": "props/emits 适合父子直接通信，数据流清晰可追踪，但深层嵌套时逐层传递很繁琐（prop drilling）。provide/inject 适合祖先组件向后代组件跨层级传数据，不需要中间组件介入，适合主题、语言、用户信息等全局配置。坑：1) inject 的数据不是响应式的除非 provide 的是 ref/reactive；2) 数据流不直观难以追踪调试；3) 默认值仅在 inject 不到对应 key 时生效。建议在 provide 侧统一修改数据而非在 inject 侧修改，保持单向数据流。",
    },

    # ======================================================================
    # L5 模糊边界题（需要从文档推断，没有原文可抄）
    # ======================================================================
    {
        "id": 15,
        "domain": "FastAPI",
        "difficulty": "L5",
        "negative": False,
        "question": "FastAPI 应用部署到生产环境时，除了代码本身，API 文档（Swagger UI）怎么处理？关掉还是保留？怎么根据环境切换？",
        "golden_answer": "FastAPI 的 Swagger UI 和 ReDoc 默认开启，生产环境可以通过 app = FastAPI(docs_url=None, redoc_url=None) 关闭。更推荐的做法是通过环境变量控制：根据环境决定是否设置 docs_url。也可以保留文档但加认证保护。OpenAPI schema 的路径也可以通过 openapi_url 参数控制。如果保留文档，建议不要暴露敏感的内部路由信息，可以使用 OpenAPI 的 tags 和 include_in_schema 参数精确控制哪些路由出现在文档中。",
    },
    {
        "id": 16,
        "domain": "Vue3",
        "difficulty": "L5",
        "negative": False,
        "question": "Vue3 的 <Suspense> 和 <Teleport> 分别解决什么问题？什么时候该用它们？",
        "golden_answer": "<Suspense> 用于协调异步依赖——当组件树中有异步组件或带有 async setup() 的组件时，<Suspense> 可以在等待期间展示 fallback 内容（加载状态），支持嵌套和多个异步依赖并发等待。<Teleport> 用于将组件模板的一部分渲染到 DOM 中指定的其他位置——比如模态框需要渲染到 body 下避免 CSS 层叠或 overflow:hidden 限制，用 <Teleport to='body'> 包裹即可。两者互不冲突，可以组合使用。",
    },

    # ======================================================================
    # 负样本 — 知识库不包含的领域，应触发拒答
    # ======================================================================

    # 完全无关
    {
        "id": 17,
        "domain": "Rust",
        "difficulty": "L4",
        "negative": True,
        "question": "Rust 的所有权（ownership）和借用（borrowing）机制是怎么工作的？和垃圾回收有什么区别？",
        "golden_answer": "",
    },
    {
        "id": 18,
        "domain": "机器学习",
        "difficulty": "L4",
        "negative": True,
        "question": "Transformer 的自注意力机制计算公式是什么？多头注意力和单头注意力有什么区别？",
        "golden_answer": "",
    },
    # 相似技术干扰
    {
        "id": 19,
        "domain": "React",
        "difficulty": "L4",
        "negative": True,
        "question": "React 的 useEffect 的依赖数组为空、不传依赖数组、传了依赖数组这三种情况，执行时机分别是什么？",
        "golden_answer": "",
    },
    {
        "id": 20,
        "domain": "Go",
        "difficulty": "L4",
        "negative": True,
        "question": "Go 语言的 goroutine 和 channel 是怎么实现并发的？和 Python 的 asyncio 有什么区别？",
        "golden_answer": "",
    },
]
