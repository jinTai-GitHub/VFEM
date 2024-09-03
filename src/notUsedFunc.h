    void getNeighborNodes(OcTreeCell* &node, const uint64_t & depth, std::vector<OcTreeCell*>& neighborNodes) {
        //计算出同级邻居节点的莫顿码并赋值给neighborNodes
        //x 方向(每个方向只需要找一个，因为八叉树分解出来的一定有3个方向是同胞单元)
        if (depth<1){//为什么会小于1,装填6个本体
            for(int i = 0; i < 6; ++i){neighborNodes.push_back(node);}
            return;
        }
        uint64_t sameDepthNeighbor_x = (node->mortonCode ^ 0b1)&0b111;//x方向邻居的父节点编码(0-7)
        uint64_t sameDepthNeighbor_y = (node->mortonCode ^ 0b10)&0b111;
        uint64_t sameDepthNeighbor_z = (node->mortonCode ^ 0b100)&0b111;
        //前三个单元必定是同一父节点的同胞单元，所以直接获取
        neighborNodes.push_back(node->parent->children[sameDepthNeighbor_x]);
        neighborNodes.push_back(node->parent->children[sameDepthNeighbor_y]);
        neighborNodes.push_back(node->parent->children[sameDepthNeighbor_z]);
        //后三个单元需要计算mortoncode
        uint64_t xCode, yCode, zCode, xNeiborCodeX, yNeighborCodeY, zNeighborCodeZ;
        uint64_t xNeiborMortonCode,yNeighborMortonCode,zNeighborMortonCode;
        libmorton::m3D_d_magicbits(node->mortonCode, xCode, yCode, zCode);
        xNeiborCodeX = neighborMortonCode(xCode, depth);
        yNeighborCodeY = neighborMortonCode(yCode, depth);
        zNeighborCodeZ = neighborMortonCode(zCode, depth);
        if (xNeiborCodeX != xCode){
            xNeiborMortonCode = libmorton::morton3D_64_encode(xNeiborCodeX, yCode, zCode);
            neighborNodes.push_back(this->getNodeFromMortonCode(xNeiborMortonCode,depth));
        }
        if (yNeighborCodeY != yCode){
            yNeighborMortonCode = libmorton::morton3D_64_encode(xCode, yNeighborCodeY, zCode);
            neighborNodes.push_back(this->getNodeFromMortonCode(yNeighborMortonCode,depth));
        }
        if (zNeighborCodeZ != zCode){ 
            zNeighborMortonCode = libmorton::morton3D_64_encode(xCode, yCode, zNeighborCodeZ);
            neighborNodes.push_back(this->getNodeFromMortonCode(zNeighborMortonCode,depth));
        }
        return;
    }//endFunc