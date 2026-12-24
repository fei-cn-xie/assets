#include <cstdio>
int main() {
        
    int a = 10;
    int* p = &a;   // p 保存 a 的地址
    *p = 20;       // 通过指针修改 a
    printf("a = %d\n", a); // 输出 a 的值

    int a1 = 10;
    int& r = a1;    // r 是 a 的别名
    r = 20;        // 修改的是 a
    printf("a1 = %d\n", a1); // 输出 a 的值
}

