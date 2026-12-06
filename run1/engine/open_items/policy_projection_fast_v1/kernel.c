#include <stdint.h>
#include <stddef.h>

int projection_abi_version(void) { return 1; }

static float lift_value(const float *v, int64_t width, int64_t c,
                        int64_t yl,int64_t yr,int64_t xl,int64_t xr,float yw,float xw) {
    float a=v[(yl*width+xl)*3+c]*(1.0f-xw);
    float b=v[(yl*width+xr)*3+c]*xw;
    float top=a+b;
    a=v[(yr*width+xl)*3+c]*(1.0f-xw);
    b=v[(yr*width+xr)*3+c]*xw;
    float bottom=a+b;
    a=top*(1.0f-yw);b=bottom*yw;
    return a+b;
}

void update(float *candidate,const float *before,const float *mask,
            const float *pos,const float *neg,int64_t height,int64_t width,int64_t canonical_width,
            const int64_t *yl,const int64_t *yr,const float *yw,
            const int64_t *xl,const int64_t *xr,const float *xw) {
    for(int64_t y=0;y<height;y++)for(int64_t x=0;x<width;x++) {
        int64_t index=y*width+x;
        if(mask && mask[index]==0.0f) {
            for(int64_t c=0;c<3;c++)candidate[index*3+c]=before[index*3+c];
            continue;
        }
        for(int64_t c=0;c<3;c++) {
            float p=lift_value(pos,canonical_width,c,yl[y],yr[y],xl[x],xr[x],yw[y],xw[x]);
            float n=lift_value(neg,canonical_width,c,yl[y],yr[y],xl[x],xr[x],yw[y],xw[x]);
            float old=candidate[index*3+c];
            float positive=p*(1.0f-old);
            float negative=n*old;
            float value=old+positive;
            value=value-negative;
            candidate[index*3+c]=value<0.0f?0.0f:(value>1.0f?1.0f:value);
        }
    }
}

void blend(float *out,const float *before,const float *candidate,const float *mask,int64_t pixels) {
    for(int64_t i=0;i<pixels;i++) {
        float weight=mask?mask[i]:1.0f;
        for(int64_t c=0;c<3;c++) {
            int64_t j=i*3+c;
            if(weight==0.0f)out[j]=before[j];
            else if(weight==1.0f)out[j]=candidate[j];
            else {
                float d=candidate[j]-before[j];
                float weighted=weight*d;
                out[j]=before[j]+weighted;
            }
        }
    }
}
