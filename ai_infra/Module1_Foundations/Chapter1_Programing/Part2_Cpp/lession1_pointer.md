下面按“先打基础，再讲智能指针所有权和生命周期”的顺序来。最后给出一个可运行示例，满足完成标准。

---

## 1. 指针与引用

### 指针 `T*`

```cpp
int a = 10;
int* p = &a;   // p 保存 a 的地址
*p = 20;       // 通过指针修改 a
```

特点：

- 指针是一个对象，保存地址。
- 可以为 `nullptr`。
- 可以改变指向：`p = &b;`
- 需要解引用 `*p` 访问对象。
- 指针本身有生命周期，它指向的对象有另一个生命周期。
- 指针不拥有对象：指针销毁不代表它指向的对象销毁。

### 引用 `T&`

```cpp
int a = 10;
int& r = a;    // r 是 a 的别名
r = 20;        // 修改的是 a
```

特点：

- 引用必须初始化。
- 引用一旦绑定，不能再改绑到别的对象。
- 没有“空引用”概念。
- 使用引用不需要解引用。
- 引用通常用于函数参数/返回值，避免拷贝。
- 引用不拥有对象。

### 核心区别

| 对比 | 指针 | 引用 |
|---|---|---|
| 是否可空 | 可以 `nullptr` | 通常不可空 |
| 是否可改指向 | 可以 | 不可以 |
| 是否必须初始化 | 不一定 | 必须 |
| 语法 | `*p` 访问 | 直接使用 |
| 所有权 | 不拥有 | 不拥有 |

一句话：**指针是“保存地址的变量”，引用是“对象的别名”**。二者都不负责对象生命周期。

---

## 2. `const` 的基本用法

### 2.1 普通变量

```cpp
const int x = 10;
// x = 20; // 错误
```

### 2.2 指针和 `const`：看 `const` 在 `*` 哪边

```cpp
int a = 1, b = 2;

const int* p1 = &a;      // 指向 const int：不能通过 p1 改 a
// *p1 = 3;              // 错误
p1 = &b;                 // 可以，p1 可以改指向

int* const p2 = &a;      // const 指针：p2 不能改指向
*p2 = 3;                 // 可以，能改 a
// p2 = &b;              // 错误

const int* const p3 = &a; // 既不能改指向，也不能通过它改对象
```

记忆方法：

- `const int* p`：**指向的内容是 const**。
- `int* const p`：**指针本身是 const**。
- `const int* const p`：两者都是 const。

### 2.3 `const` 引用

```cpp
void print(const std::string& s);
```

- 避免拷贝。
- 保证函数不修改传入对象。
- `const T&` 可以绑定临时对象，并延长其生命周期到引用作用域结束。

### 2.4 `const` 成员函数

```cpp
class A {
public:
    int get() const { return value; } // 不修改对象
private:
    int value = 0;
};
```

`const` 对象只能调用 `const` 成员函数。

### 2.5 智能指针中的 `const`

```cpp
std::unique_ptr<int> p = std::make_unique<int>(1);

const std::unique_ptr<int> cp = std::move(p);
// cp 本身不能移动/重置
// *cp = 2; 仍然可以，因为 int 不是 const

std::unique_ptr<const int> pc = std::make_unique<const int>(1);
// *pc = 2; // 错误，对象是 const
```

`shared_ptr` 同理：`const shared_ptr<T>` 表示指针对象本身不能改，`shared_ptr<const T>` 表示指向对象不能改。

---

## 3. 智能指针的核心：所有权和生命周期

普通指针只“指向”对象，不负责销毁。智能指针通过 RAII 管理对象生命周期：

- 构造时获得资源。
- 析构时释放资源。
- 通过“所有权”规则决定谁负责释放。

两种主要所有权模型：

| 智能指针 | 所有权模型 | 生命周期 |
|---|---|---|
| `std::unique_ptr` | 独占所有权 | 只能有一个所有者，所有者销毁时对象销毁 |
| `std::shared_ptr` | 共享所有权 | 多个所有者，最后一个所有者销毁时对象销毁 |

---

## 4. `std::unique_ptr`：独占所有权

```cpp
auto p = std::make_unique<Resource>("unique");
```

特点：

- 同一时刻只能有一个 `unique_ptr` 拥有对象。
- 不能拷贝：

```cpp
auto p2 = p; // 错误
```

- 可以移动，转移所有权：

```cpp
auto p2 = std::move(p); // p 变为空，p2 拥有对象
```

- `p` 销毁时，如果它仍拥有对象，对象被销毁。
- 开销很小，通常和裸指针一样大。
- 适合“明确只有一个所有者”的场景。

生命周期示意：

```text
unique_ptr p ──拥有──> Resource
p 析构 / reset / move 走 => Resource 被销毁或所有权转移
```

移动后：

```cpp
auto p = std::make_unique<Resource>("A");
auto q = std::move(p);
// p == nullptr
// q 拥有 Resource
```

---

## 5. `std::shared_ptr`：共享所有权

```cpp
auto s1 = std::make_shared<Resource>("shared");
auto s2 = s1; // 拷贝，引用计数增加
```

特点：

- 多个 `shared_ptr` 可以共同拥有同一个对象。
- 内部有引用计数。
- 拷贝增加引用计数，销毁减少引用计数。
- 最后一个 `shared_ptr` 销毁时，对象销毁。
- 适合“多个地方需要共享对象生命周期”的场景。
- 有控制块和引用计数开销。
- 注意循环引用：`shared_ptr` 互相持有会导致对象无法释放，可用 `weak_ptr` 打破。

生命周期示意：

```text
s1 ─┐
    ├──共享所有权──> Resource
s2 ─┘

引用计数：2 -> 1 -> 0 时 Resource 销毁
```

注意：`shared_ptr` 的引用计数操作是线程安全的，但通过它访问对象本身并不自动线程安全。

---

## 6. 两者核心区别

| 对比 | `unique_ptr` | `shared_ptr` |
|---|---|---|
| 所有权 | 独占 | 共享 |
| 能否拷贝 | 不能 | 可以 |
| 能否移动 | 可以 | 可以 |
| 生命周期结束条件 | 唯一所有者销毁 | 最后一个所有者销毁 |
| 引用计数 | 无 | 有 |
| 开销 | 很小 | 控制块/计数开销 |
| 典型场景 | 资源只有一个主人 | 多个对象共享生命周期 |
| 循环引用风险 | 无 | 有，需 `weak_ptr` |

一句话：

- **`unique_ptr`：一个对象只有一个主人，主人没了对象就没了。**
- **`shared_ptr`：一个对象有多个主人，最后一个主人没了对象才没。**

---

## 7. 简单示例：观察构造和析构

```cpp
#include <iostream>
#include <memory>
#include <string>

struct Resource {
    std::string name;

    explicit Resource(std::string n) : name(std::move(n)) {
        std::cout << "构造 Resource: " << name << "\n";
    }

    ~Resource() {
        std::cout << "析构 Resource: " << name << "\n";
    }

    void use() const {
        std::cout << "使用 Resource: " << name << "\n";
    }
};

void unique_demo() {
    std::cout << "--- unique_ptr ---\n";

    auto u1 = std::make_unique<Resource>("unique");
    u1->use();

    // 转移所有权：u1 变空，u2 成为唯一所有者
    auto u2 = std::move(u1);

    if (!u1) {
        std::cout << "u1 已为空\n";
    }

    u2->use();
    // 函数结束时 u2 析构，Resource 被销毁
}

void shared_demo() {
    std::cout << "--- shared_ptr ---\n";

    auto s1 = std::make_shared<Resource>("shared");
    std::cout << "use_count = " << s1.use_count() << "\n"; // 1

    {
        auto s2 = s1; // 共享所有权，引用计数 +1
        std::cout << "use_count = " << s1.use_count() << "\n"; // 2
        s2->use();
    } // s2 析构，引用计数 -1

    std::cout << "use_count = " << s1.use_count() << "\n"; // 1
    // 函数结束时 s1 析构，引用计数归零，Resource 销毁
}

int main() {
    unique_demo();
    shared_demo();
}
```

预期输出大致为：

```text
--- unique_ptr ---
构造 Resource: unique
使用 Resource: unique
u1 已为空
使用 Resource: unique
析构 Resource: unique
--- shared_ptr ---
构造 Resource: shared
use_count = 1
use_count = 2
使用 Resource: shared
use_count = 1
析构 Resource: shared
```

关键观察：

- `unique_ptr` 移动后，`u1` 为空，但对象没有销毁；`u2` 成为唯一所有者，函数结束时才销毁。
- `shared_ptr` 拷贝后引用计数变成 2；内层 `s2` 销毁后变回 1；最后 `s1` 销毁后对象才销毁。

---

## 8. 自检：你应该能回答

1. `unique_ptr` 为什么不能拷贝？  
   因为拷贝会产生两个“唯一所有者”，破坏独占所有权；只能移动转移所有权。

2. `shared_ptr` 什么时候销毁对象？  
   最后一个拥有该对象的 `shared_ptr` 被销毁或重置时，引用计数归零，对象销毁。

3. `const std::unique_ptr<T>` 和 `std::unique_ptr<const T>` 有什么区别？  
   前者是指针本身 const，不能移动/重置；后者是对象 const，不能修改 `*ptr`。

4. 指针/引用拥有对象吗？  
   不拥有。它们不负责对象生命周期。

完成标准对应：你现在应该能解释：**`unique_ptr` 是独占所有权，不能拷贝只能移动；`shared_ptr` 是共享所有权，通过引用计数让最后一个所有者销毁对象。** 上面的示例就是最小验证。