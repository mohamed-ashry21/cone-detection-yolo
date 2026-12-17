import cv2
import os
import sys
import numpy as np

class perception:
    def __init__(self,video_path,cars_image_path=None):
        self.video_path=video_path
        self.cars_image_path_=cars_image_path
        #self.lanes_path=lanes_image_path


        pass
    def video_processing(self,output_path):
        try:
            
            Input_video=cv2.VideoCapture(self.video_path)

            width=int(Input_video.get(cv2.CAP_PROP_FRAME_WIDTH))
            height=int(Input_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps=int(Input_video.get(cv2.CAP_PROP_FPS))
            print(f"Width:{width} x  height:{height} at {fps} frames")

            fourcc=cv2.VideoWriter_fourcc(*'mp4v')
            Car_processed=cv2.VideoWriter(output_path,fourcc,fps,(900,600))

            Lowery=np.array([15,50,75])
            uppery=np.array([40,255,255])
            Lowerb=np.array([100,80,75])
            upperb=np.array([130,255,255])
            kernel=np.ones((7,7),np.uint8)
            roi_mask=np.zeros((600,900),np.uint8)
            cv2.rectangle(roi_mask,(50,50),(850,550),255,-1)
            cv2.imshow('roi',roi_mask)

            Begin=True
            while Begin :
               Begin , frame=Input_video.read()
               if Begin:
                
                resized_frame = cv2.resize(frame, (900, 600))
                hsv_img=cv2.cvtColor(resized_frame,cv2.COLOR_BGR2HSV)
                masky=cv2.inRange(hsv_img,Lowery,uppery) 
                masky=cv2.morphologyEx(masky,cv2.MORPH_CLOSE,kernel)
                masky=cv2.bitwise_and(masky,roi_mask)

                maskb= cv2.inRange(hsv_img,Lowerb,upperb)
                maskb=cv2.morphologyEx(maskb,cv2.MORPH_CLOSE,kernel)
                maskb=cv2.bitwise_and(maskb,roi_mask)

                contoursy , _ =cv2.findContours(masky,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                contoursb , _ =cv2.findContours(maskb,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                
                if  len(contoursy) != 0:
                    for contour in contoursy:
                     if cv2.contourArea(contour) > 250:
                        x,y,w,h=cv2.boundingRect(contour)
                        cv2.rectangle(resized_frame,(x,y),(x+w,y+h),(0,255,0),3)
                
                if  len(contoursb) != 0:
                    for contour in contoursb:
                     if cv2.contourArea(contour) > 250:
                        x,y,w,h=cv2.boundingRect(contour)
                        cv2.rectangle(resized_frame,(x,y),(x+w,y+h),(0,0,255),3)
                
                cv2.imshow('processed',resized_frame)
                cv2.imshow('masky',masky)      
                cv2.imshow('maskb',maskb)      
                Car_processed.write(resized_frame)

                Key = cv2.waitKey(10) & 0xFF
                if Key==ord('q'):
                    break
                
            
            Input_video.release()
            Car_processed.release()
            cv2.destroyAllWindows()

            return True
        except Exception as e:
            print(f"Error in video proccessing:{e}")
            return  False
        
    def Image_classifier(self,output_path):
       
     pass   
def main():
    #### main code ####
    script_dir=os.path.dirname(os.path.abspath(__file__))
    data_dir=os.path.join(script_dir,"data")
    results_dir=os.path.join(script_dir,"results")
    

    input=os.path.join(data_dir,"car.mp4")
    output=os.path.join(results_dir,"proccesed.mp4")
    os.makedirs("results",exist_ok=True)

    M=perception(input)
    Check=M.video_processing(output)
    

    if not Check:
        print("error in video processing")
        sys.exit(1)

    
    pass
    
if __name__== "__main__":
   try:
    main()  
   except KeyboardInterrupt:
    print(f"keyboard shutdown")
    sys.exit(130)  
     
     
