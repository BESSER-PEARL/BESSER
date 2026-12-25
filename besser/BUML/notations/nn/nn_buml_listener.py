import keyword
import logging

from besser.BUML.metamodel import nn as metamodel

from .NNParser import NNParser
from .NNListener import NNListener

logger = logging.getLogger(__name__)


class NeuralNetworkASTListener(NNListener):

    def __init__(self, output):
        self.output = output
        self.__nn_name = ""
        self.__variables = {"nn_model", *dir(metamodel), *keyword.kwlist}  # taken in the written file
        self.__sub_nns = {}  # name of a sub-network: its variable, and the variables of its layers
        self.__modules = {}  # name of a module of the network itself: the call that adds it
        self.__sub_layers = {}  # the same for the layers of the sub-networks

    def __variable(self, name):
        """A variable for the module ``name``. Modules can share a name: ``f1`` in two sub-networks."""
        variable, number = name, 2
        while variable in self.__variables:
            variable, number = f"{name}_{number}", number + 1
        self.__variables.add(variable)
        return variable

    def __add_module(self, name, call):
        if name in self.__modules:
            logger.warning("'%s' is defined more than once in the network: only the last one is read.", name)
        self.__modules[name] = call

    def enterNeuralNetwork(self, ctx: NNParser.NeuralNetworkContext):
        text = "from besser.BUML.metamodel.nn import *\n\n"
        self.__nn_name = ctx.ID().getText()
        text += "# Neural network definition\n"
        text += "nn_model: NN = NN(name=\"" + self.__nn_name + "\")\n\n"
        self.output.write(text)

    def enterParameters(self, ctx: NNParser.ParametersContext):
        text = "# Configuration parameters of the NN\n"
        text += "config_params = Configuration(batch_size=" + ctx.INT(0).getText() \
        + ", epochs=" + ctx.INT(1).getText() + ", learning_rate=" + ctx.DOUBLE(0).getText() \
        + ", optimizer=" + ctx.STRING().getText() + ", metrics=" + ctx.strList().getText() \
        + ", loss_function=\"" + ctx.lossFunction().getText() + "\", weight_decay=" \
        + ctx.DOUBLE(1).getText() + ", momentum=" + ctx.DOUBLE(2).getText() + ")\n\n"
        self.output.write(text)

    def enterLayer(self, ctx: NNParser.LayerContext):
        l_name = ctx.ID().getText()
        variable = self.__variable(l_name)
        call = "add_layer(" + variable + ")"
        if isinstance(ctx.parentCtx, NNParser.Sub_nnContext):
            self.__sub_nns[ctx.parentCtx.ID().getText()][1].append(variable)
            self.__sub_layers[l_name] = call
        else:
            self.__add_module(l_name, call)
        self.output.write(variable + " = ")

    def exitLayer(self, ctx: NNParser.LayerContext):
        self.output.write(")\n")

    def enterConvolutional(self, ctx: NNParser.ConvolutionalContext):
        l_name = ctx.parentCtx.parentCtx.ID().getText()
        text = ctx.conv_type.text + "(name=\"" + l_name +"\""
        text += ", in_channels=" + ctx.INT(0).getText()
        text += ", out_channels=" + ctx.INT(1).getText()
        self.output.write(text)

    def enterRnn(self, ctx: NNParser.RnnContext):
        l_name = ctx.parentCtx.ID().getText()
        text = ctx.rnn_type.text + "Layer(name=\"" + l_name +"\""
        text += ", return_type=\"" + ctx.returnTypeRRN().getText() + "\""
        if ctx.i_size:
            text += ", input_size=" + ctx.INT(0).getText()
            text += ", hidden_size=" + ctx.INT(1).getText()
        else:
            text += ", hidden_size=" + ctx.INT(0).getText()
        if ctx.bid:
            text += ", bidirectional=" + ctx.bid.text
        if ctx.dout:
            text += ", dropout=" + ctx.dout.text
        if ctx.b_first:
            text += ", batch_first=" + ctx.b_first.text
        self.output.write(text)

    def enterLayerParams(self, ctx: NNParser.LayerParamsContext):
        text = ""
        if ctx.activityFuncType():
            if ctx.activityFuncType().getText() != "None":
                text += ", actv_func=\"" + ctx.activityFuncType().getText() + "\""
            else:
                text += ", actv_func=None"
        if ctx.STRING():
            text += ", name_layer_input=\"" + ctx.STRING().getText() + "\""
        if ctx.BOOL():
            text += ", input_reused=\"" + ctx.BOOL().getText() + "\""
        self.output.write(text)

    def enterCnnParams(self, ctx: NNParser.CnnParamsContext):
        text=""
        if ctx.kernel:
            text = ", kernel_dim=" + ctx.kernel.getText()
        if ctx.stride:
            text += ", stride_dim=" + ctx.stride.getText()
        if ctx.paddingType():
            text += ", paddingType=\"" + ctx.paddingType().getText() + "\""
        if ctx.INT():
            text += ", padding_amount=" + ctx.INT().getText()
        self.output.write(text)

    def enterPooling(self, ctx: NNParser.PoolingContext):
        l_name = ctx.parentCtx.parentCtx.ID().getText()
        text = "PoolingLayer(name=\"" + l_name +"\""
        text += ", pooling_type=\"" + ctx.poolingType().getText() + "\""
        text += ", dimension=\"" + ctx.dimensionality().getText() + "\""
        if ctx.intList():
            text += ", output_dim=" + ctx.intList().getText()
        self.output.write(text)

    def enterFlatten(self, ctx: NNParser.FlattenContext):
        l_name = ctx.parentCtx.parentCtx.ID().getText()
        text = "FlattenLayer(name=\"" + l_name +"\""
        if ctx.INT(0):
            text += ", start_dim=" + ctx.INT(0).getText()
        if ctx.INT(1):
            text += ", end_dim=" + ctx.INT(1).getText()
        self.output.write(text)

    def enterDropout(self, ctx: NNParser.DropoutContext):
        l_name = ctx.parentCtx.parentCtx.ID().getText()
        text = "DropoutLayer(name=\"" + l_name +"\", rate=" + ctx.DOUBLE().getText()
        self.output.write(text)

    def enterLinear(self, ctx: NNParser.LinearContext):
        l_name = ctx.parentCtx.parentCtx.ID().getText()
        text = "LinearLayer(name=\"" + l_name +"\""
        text += ", in_features=" + ctx.INT(0).getText()
        text += ", out_features=" + ctx.INT(1).getText()
        self.output.write(text)

    def enterEmbedding(self, ctx: NNParser.EmbeddingContext):
        l_name = ctx.parentCtx.parentCtx.ID().getText()
        text = "EmbeddingLayer(name=\"" + l_name +"\""
        text += ", num_embeddings=" + ctx.INT(0).getText()
        text += ", embedding_dim=" + ctx.INT(1).getText()
        self.output.write(text)

    def enterSub_nn(self, ctx: NNParser.Sub_nnContext):
        l_name = ctx.ID().getText()
        if l_name in self.__sub_nns:
            return  # written in several pieces: the layers of all of them go into one
        variable = self.__variable(l_name)
        self.__sub_nns[l_name] = (variable, [])
        self.__add_module(l_name, "add_sub_nn(" + variable + ")")
        text = "\n" + variable + ": NN = NN(name=\"" + l_name +"\")\n"
        self.output.write(text)

    def enterModules(self, ctx: NNParser.ModulesContext):
        text = "\n# Adding layers, sub-layers, and parameters to NNs\n"
        for sub_nn, sub_layers in self.__sub_nns.values():
            for sub_layer in sub_layers:
                text += sub_nn + ".add_layer(" + sub_layer +')\n'
        listed = [str(module) for module in ctx.ID()]
        for module in listed:
            call = self.__modules.get(module) or self.__sub_layers.get(module)
            if call:
                text += "nn_model." + call + "\n"
            else:
                logger.warning("'%s' is listed under 'modules' but not defined: it is left out.", module)
        for module in self.__modules:
            if module not in listed:
                logger.warning("'%s' is defined but not listed under 'modules': it is left out.", module)
        self.output.write(text)

    def enterTrainingDataset(self, ctx: NNParser.TrainingDatasetContext):
        text = "\n# Training dataset definition\n"
        tab = "\n" + ("\t" * 7)
        text += "train_data = Dataset(name=\"" + ctx.ID().getText() + "\","\
                + tab + "path_data=r" + ctx.STRING().getText() + ","\
                + tab + "task_type=\"" + ctx.taskType().getText() + "\","\
                + tab + "input_format=\"" + ctx.inputFormat().getText() + "\","\
                + tab + "image=Image(shape=" + ctx.intList().getText() + ")," + tab + "labels={"
        for label in ctx.label():
            text += "Label(col_name=" + label.STRING(0).getText() + ", label_name=" + label.STRING(1).getText() + "), "
        text = text[:-2]
        text += "})\n"
        self.output.write(text)

    def enterTestDataset(self, ctx: NNParser.TestDatasetContext):
        text = "\n# Test dataset definition\n"
        tab = "\n" + ("\t" * 6)
        text += "test_data = Dataset(name=\"" + ctx.ID().getText() + "\","\
                + tab + "path_data=r" + ctx.STRING().getText() + ")\n"
        self.output.write(text)

    def enterTensorOp(self, ctx: NNParser.TensorOpContext):
        t_name = ctx.ID().getText()
        variable = self.__variable(t_name)
        self.__add_module(t_name, "add_tensor_op(" + variable + ")")
        text = variable + " = TensorOp(name=\"" + t_name + "\", tns_type=\"" + ctx.tensorOpType().getText() + "\""
        if ctx.INT():
            text += ", concatenate_dim=" + ctx.INT().getText()
        if ctx.intStrList():
            text += ", layers_of_tensors=" + ctx.intStrList().getText()
        if ctx.reshape:
            text += ", reshape_dim=" + ctx.reshape.getText()
        if ctx.transpose:
            text += ", transpose_dim=" + ctx.transpose.getText()
        if ctx.permute:
            text += ", permute_dim=" + ctx.permute.getText()
        if ctx.after_ativ:
            text += ", after_activ_func=" + ctx.after_ativ.getText()
        if ctx.input_ref:
            text += ", input_reused=" + ctx.input_ref.getText()
        text += ")\n"
        self.output.write(text)

    def exitNeuralNetwork(self, ctx: NNParser.NeuralNetworkContext):
        if not ctx.parameters():
            self.default_config_params()
        text = "\n" + "nn_model.configuration = config_params\n"
        if not ctx.trainingDataset():
            self.default_training_dataset()
        if not ctx.testDataset():
            self.default_test_dataset()
        text += "nn_model.train_data = train_data\n"
        text += "nn_model.test_data = test_data\n"
        self.output.write(text)

    def default_config_params(self):
        text = "\n# Configuration parameters of the NN\n"
        text += "config_params = Configuration(batch_size=32,"\
                + "\n\t" + "epochs=10,"\
                + "\n\t" + "learning_rate=0.001,"\
                + "\n\t" + "optimizer=\"adam\","\
                + "\n\t" + "metrics=[\"accuracy\"],"\
                + "\n\t" + "loss_function=\"crossentropy\","\
                + "\n\t" + "weight_decay=0.0, momentum=0.0)\n"
        self.output.write(text)

    def default_training_dataset(self):
        text = "\n# Training dataset definition\n"
        text += "train_data = Dataset(name=\"train_data\","\
                + "\n\t" + "path_data=\"path_to_data\","\
                + "\n\t" + "task_type=\"binary\","\
                + "\n\t" + "input_format=\"images\","\
                + "\n\t" + "image=Image(shape=[224, 224]),"\
                + "\n\t" + "labels={Label(col_name=\"label\", label_name=\"class\")})\n"
        self.output.write(text)

    def default_test_dataset(self):
        text = "\n# Test dataset definition\n"
        text += "test_data = Dataset(name=\"test_data\","\
                + "\n\t" + "path_data=\"path_to_data\")\n"
        self.output.write(text)
