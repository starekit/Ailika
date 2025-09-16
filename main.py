from Train.train import Train

def main():
   data_path="E:/AiliKa/Data"
   project_name="AiliKa"
   model_train=Train(data_path,10,project_name,"wandb")
   model_train.train()


if __name__ == "__main__":
    main()