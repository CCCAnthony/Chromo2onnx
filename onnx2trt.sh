trtexec 	--onnx=<msda1.onnx> \ 						#指定onnx模型文件
        	--explicitBatch \ 							#在构建引擎时使用显式批大小(默认=隐式)显示批处理
        	--saveEngine=<msda1.engine> \ 		#输出engine
        	--workspace=<1024> \ 			#设置工作空间大小单位是MB(默认为16MB)
        	--fp16 										#除了fp32之外，还启用fp16精度(默认=禁用)

trtexec --onnx=msda1.onnx --explicitBatch --saveEngine=msda1.engine --workspace=2048 --fp16 --minShapes=input:1x3x100x100 --optShapes=input:1x3x336x336 --maxShapes=input:50x3x400x400
