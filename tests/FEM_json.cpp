#include  "../src/jsonVFEM.h"

int main(int argc, char *argv[]) {

    



    std::ofstream o("test.json");
    o << j.dump(4);
    o.close();

    return 0;
}