#include <iostream>
#include <string>
#include <fstream>//文件流
#include <sstream>
#include <vector>
int main() {
    std::ifstream file("./outs/obj001_multi_obsData.csv");
    if (file.is_open()) {
        std::string line;
        std::vector<std::string> items;
        std::string item;
        while (std::getline(file, line)) {
            std::istringstream ssLine(line);
            while (std::getline(ssLine, item, ',')){
                items.push_back(item);
                std::cout << item<<",";
            }
            std::cout << std::endl;
        }
        file.close();
    } else {
        std::cout << "Unable to open file" << std::endl;
    }
}


