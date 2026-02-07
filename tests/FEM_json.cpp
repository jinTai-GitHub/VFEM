#include "../src/eigenJson.h" 
#include "../src/jsonVFEM.h"  

int main (int argc, char *argv[]) {
    using namespace nlohmann;

    VFEMinfo vfemInfo;
    vfemInfo.initLog();
    json j = vfemInfo;

    std::ofstream o("test.json");
    o << j.dump(4);
    o.close();
    
    std::ifstream i("test.json");
    i >> j;
    i.close();

    VFEMinfo vfemInfo2 = j;
    vfemInfo2.setLogger(vfemInfo.getLogger());
    vfemInfo2.logInfo();
    std::cout << "success!"<< std::endl;
    
    return 0;
}