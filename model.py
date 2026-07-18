import torch
import torch.nn as nn
from transformers import GPTNeoModel

MODEL_NAME="EleutherAI/gpt-neo-125M"
HIDDEN_SIZE=768
PROJECTION_SIZE=256
DROPOUT=0.3

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=GPTNeoModel.from_pretrained(MODEL_NAME)
        self.projection=nn.Sequential(
            nn.Linear(HIDDEN_SIZE,PROJECTION_SIZE),
            nn.ReLU(),
            nn.Dropout(DROPOUT)
        )

    def mean_pooling(self,last_hidden_state,attention_mask):
        mask=attention_mask.unsqueeze(-1).float()
        embeddings=last_hidden_state*mask
        embeddings=embeddings.sum(dim=1)
        mask=mask.sum(dim=1).clamp(min=1e-9)
        return embeddings/mask

    def forward(self,input_ids,attention_mask):
        outputs=self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        features=self.mean_pooling(
            outputs.last_hidden_state,
            attention_mask
        )
        features=self.projection(features)
        return features

class DecisionNode(nn.Module):
    def __init__(self,in_features):
        super().__init__()
        self.decision=nn.Linear(in_features,1)
    def forward(self,x):
        return torch.sigmoid(self.decision(x))


class LeafNode(nn.Module):
    def __init__(self,num_classes):
        super().__init__()
        self.logits=nn.Parameter(torch.randn(num_classes))
    def forward(self):
        return torch.softmax(self.logits,dim=0)
    
class DecisionTree(nn.Module):
    def __init__(self,in_features,num_classes,depth=3):
        super().__init__()
        self.depth=depth
        self.num_decisions=2**depth-1
        self.num_leaves=2**depth
        self.decision_nodes=nn.ModuleList([
            DecisionNode(in_features)
            for _ in range(self.num_decisions)
        ])
        self.leaf_nodes=nn.ModuleList([
            LeafNode(num_classes)
            for _ in range(self.num_leaves)
        ])

    def forward(self,x):
        batch_size=x.size(0)
        routing=x.new_ones(batch_size,1)
        node=0

        for level in range(self.depth):
            nodes=2**level
            probs=[]
            for _ in range(nodes):
                probs.append(self.decision_nodes[node](x))
                node+=1
            probs=torch.cat(probs,dim=1)
            routing=routing.unsqueeze(-1)
            left=routing*probs.unsqueeze(1)
            right=routing*(1-probs.unsqueeze(1))
            routing=torch.cat([left,right],dim=2)
            routing=routing.view(batch_size,-1)
        leaf_probs=torch.stack(
            [leaf() for leaf in self.leaf_nodes],
            dim=0
        )
        output=torch.matmul(routing,leaf_probs)
        return output


class DecisionForest(nn.Module):
    def __init__(self,in_features,num_classes,num_trees=5,depth=3):
        super().__init__()
        self.trees=nn.ModuleList([
            DecisionTree(
                in_features,
                num_classes,
                depth
            )
            for _ in range(num_trees)
        ])

    def forward(self,x):
        outputs=[]
        for tree in self.trees:
            outputs.append(tree(x))
        outputs=torch.stack(outputs,dim=0)
        return outputs.mean(dim=0)
    
NUM_CLASSES=7
NUM_TREES=5
TREE_DEPTH=3

class CADLFSA(nn.Module):
    def __init__(
        self,
        num_classes=NUM_CLASSES,
        num_trees=NUM_TREES,
        tree_depth=TREE_DEPTH
    ):
        super().__init__()
        self.feature_extractor=FeatureExtractor()
        self.classifier=DecisionForest(
            in_features=PROJECTION_SIZE,
            num_classes=num_classes,
            num_trees=num_trees,
            depth=tree_depth
        )

    def forward(self,input_ids,attention_mask):
        features=self.feature_extractor(
            input_ids,
            attention_mask
        )
        logits=self.classifier(features)
        return logits

def build_model():
    return CADLFSA()

if __name__=="__main__":
    model=build_model()
    input_ids=torch.randint(
        0,
        100,
        (2,128)
    )
    attention_mask=torch.ones_like(input_ids)
    output=model(
        input_ids,
        attention_mask
    )
    print(model)
    print(output.shape)